import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from rsi import population


class PopulationTest(unittest.TestCase):
    def test_only_failed_members_retry_after_cohort_ends(self):
        complete = Barrier(2, timeout=5)

        def fake_member(directory, data, devices, step, member, timeout, extras, optimizer_state):
            if member.get("retry"):
                return {"devices": devices}
            complete.wait()
            if devices == "2,3":
                member["retry"] = True
                raise RuntimeError("initial sync did not finish")
            return {"devices": devices}

        with TemporaryDirectory() as work, patch.object(population, "run_member", side_effect=fake_member) as mock:
            root = Path(work)
            args = Namespace(data=root, timeout=30, launch_arg=[], serial_retries=1)
            results = population.run_generation(args, root, [(0, 1), (2, 3)], [{}, {}], 1, False)
            self.assertEqual(results, [{"devices": "0,1"}, {"devices": "2,3"}])
            self.assertEqual([call.args[2] for call in mock.call_args_list].count("0,1"), 1)
            self.assertEqual(mock.call_args_list[-1].args[2], "2,3")

    def test_full_state_is_resumed_only_for_unchanged_survivors(self):
        def fake_trial(folder, data, devices, step, parameters, donor, timeout, extra,
                       optimizer_state, continue_optimizer):
            self.assertTrue(optimizer_state)
            checkpoint = folder / f"global_step_{step}"
            (checkpoint / "actor" / "optimizer").mkdir(parents=True)
            (checkpoint / "data.pt").touch()
            return {"checkpoint": str(checkpoint), "score": float(devices == "0,1"), "throughput": [1]}

        with TemporaryDirectory() as work, patch.object(population, "trial", side_effect=fake_trial) as mock:
            root = Path(work)
            args = Namespace(
                data=root, output=root / "experiment", groups=["0,1", "2,3"],
                generations=2, interval=1, timeout=30, seed=42, resume_run=False,
                launch_arg=[], bootstrap=None, keep_elite_optimizer=True, checkpoint_gib=0,
            )
            population.run(args)
            second = {call.args[2]: call for call in mock.call_args_list if call.args[3] == 2}
            self.assertEqual(second["0,1"].args[5], second["2,3"].args[5])
            self.assertTrue(second["0,1"].kwargs["continue_optimizer"])
            self.assertFalse(second["2,3"].kwargs["continue_optimizer"])
            champion = json.loads((args.output / "champion.json").read_text())
            self.assertEqual((champion["generation"], champion["trial"]), (2, 0))

    def test_pbt_lineage_and_restart(self):
        barrier = Barrier(2, timeout=5)
        calls = []

        def fake_trial(folder, data, devices, step, parameters, donor, timeout, extra):
            calls.append((devices, step, donor, parameters.copy()))
            barrier.wait()
            checkpoint = folder / f"global_step_{step}"
            (checkpoint / "actor").mkdir(parents=True)
            (checkpoint / "data.pt").touch()
            return {
                "checkpoint": str(checkpoint),
                "score": 0.9 if devices == "0,1" else 0.1,
                "throughput": [1.0],
            }

        with TemporaryDirectory() as work, patch.object(population, "trial", fake_trial):
            args = Namespace(
                data=Path(work), output=Path(work) / "pbt", groups=["0,1", "2,3"],
                generations=2, interval=2, timeout=30, seed=42, resume_run=False,
                launch_arg=[], bootstrap=None,
            )
            population.run(args)
            args.resume_run = True
            population.run(args)
        self.assertEqual(len(calls), 4)
        second_generation = [call for call in calls if call[1] == 4]
        self.assertTrue(all("trial-00" in Path(donor).parts for _, _, donor, _ in second_generation))
        params = {devices: value for devices, _, _, value in second_generation}
        self.assertNotEqual(params["0,1"]["lr"], params["2,3"]["lr"])

    def test_completed_founders_are_reused(self):
        parameters = {"lr": 1e-6, "kl": 0.001, "clip": 0.2, "normalize": True}
        with TemporaryDirectory() as work, patch.object(population, "trial") as trial:
            root = Path(work)
            founders = []
            for index, score in enumerate((0.2, 0.9)):
                source = root / f"prior-{index}"
                step = source / "global_step_1"
                (step / "actor").mkdir(parents=True)
                (step / "data.pt").touch()
                record = {"step": 1, "data": {"val-core/openai/gsm8k/acc/mean@1": score}}
                (source / "metrics.jsonl").write_text(json.dumps(record) + "\n")
                founders.append({"directory": str(source), "parameters": parameters})
            bootstrap = root / "founders.json"
            population.write_json(bootstrap, founders)
            args = Namespace(
                data=root, output=root / "pbt", groups=["0,1", "2,3"], generations=1,
                interval=1, timeout=30, seed=42, resume_run=False, launch_arg=[],
                bootstrap=bootstrap,
            )
            population.run(args)
            result_path = args.output / "generation-001" / "results.json"
            self.assertEqual(json.loads(result_path.read_text())["rank"], [1, 0])
            trial.assert_not_called()
