import argparse
import concurrent.futures
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rsi import launch, pipeline_search, population, schedule


class SearchTest(unittest.TestCase):
    def test_schedule_adopts_measured_parent_and_mutates_it(self):
        def measure(args, name, repetition, devices, candidate):
            step = {"tokens": 100}
            score = 0.1 if "--vpp" in candidate else 0.8
            return {"devices": devices, "score": score, "steps": {1: step, 2: step},
                    "median_throughput": 1 + len(candidate)}

        with TemporaryDirectory() as work, patch.object(schedule, "measure", side_effect=measure) as measured:
            root = Path(work)
            args = argparse.Namespace(
                output=root / "experiment", data=root, steps=2, repetitions=1, candidate=None,
                evolve_rounds=3, width=8, launch_arg=[], seed=42, accuracy_tolerance=0.01,
                work_tolerance=0.1, min_gain=0.03,
            )
            schedule.evolve(args, ["0,1,2,3,4,5,6,7", "8,9,10,11,12,13,14,15"], 8)
            archive = json.loads((args.output / "search.json").read_text())
            self.assertGreaterEqual(len(archive), 2)
            self.assertTrue(archive[0]["selected_launch_args"])
            self.assertNotIn("--vpp", archive[0]["selected_launch_args"])
            self.assertEqual(len([call for call in measured.call_args_list
                                  if call.args[1] == "incumbent"]), 2 * len(archive))
            second = json.loads((args.output / "round-002" / "proposals.json").read_text())
            self.assertEqual(archive[0]["selected_launch_args"], second["incumbent"])
            selection = json.loads((args.output / "selection.json").read_text())
            self.assertEqual(selection["proposed_launch_args"], selection["selected_launch_args"])
            calls = measured.call_count
            args.resume_run = True
            schedule.evolve(args, ["0,1,2,3,4,5,6,7", "8,9,10,11,12,13,14,15"], 8)
            self.assertEqual(calls, measured.call_count)

    def test_interleaved_genes_reach_the_megatron_runtime(self):
        options = set(schedule.mutations((), 8))
        candidate = next(option for option in options if "all" in option)
        args = launch.parser().parse_intermixed_args(["--data", ".", "--output", ".", *candidate])
        args.devices = list(range(8))
        args.ep = 4
        overrides = launch.command(args)
        for role in ("actor", "ref"):
            config = f"++actor_rollout_ref.{role}.megatron.override_transformer_config."
            for setting in ("microbatch_group_size_per_vp_stage=4", "overlap_p2p_comm=true",
                            "batch_p2p_comm=false", "overlap_p2p_comm_warmup_flush=true"):
                self.assertIn(config + setting, overrides)

    def test_kernel_report_must_match_an_ascend_genome(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "kernel.json"
            report = {"selected": "select-mul", "launch_args": ["--policy-kernel", "select-mul"]}
            population.write_json(path, {**report, "device": "npu"})
            self.assertEqual(schedule.kernel_candidate(path), "select-mul")
            population.write_json(path, {**report, "device": "cpu"})
            with self.assertRaises(ValueError):
                schedule.kernel_candidate(path)

    def test_schedule_measures_every_candidate_on_the_same_seed(self):
        def fake_trial(directory, data, devices, step, parameters, timeout, extra, save):
            self.assertIn("data.seed=17", extra)
            directory.mkdir(parents=True)
            metrics = {"perf/throughput": 5, "perf/total_num_tokens": 100, "perf/time_per_step": 20}
            rows = [json.dumps({"step": number, "data": metrics}) for number in (1, 2)]
            (directory / "metrics.jsonl").write_text("\n".join(rows), encoding="utf-8")
            return {"score": 0.6, "throughput": [5, 5], "elapsed_seconds": 50}

        with TemporaryDirectory() as work, patch.object(schedule, "trial", side_effect=fake_trial):
            root = Path(work)
            args = argparse.Namespace(output=root, data=root, steps=2, timeout=60, launch_arg=[], workload_seed=17)
            self.assertEqual(schedule.measure(args, "candidate", 0, "0,1", ("--micro", "2"))["score"], 0.6)

    def test_schedule_resume_retries_failed_sample_only(self):
        with TemporaryDirectory() as work, concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            root = Path(work)
            args = argparse.Namespace(output=root, repetitions=1, resume_run=True, replay_completed=False)
            population.write_json(root / "measurements.json", {
                "baseline": [{"devices": "0,1", "error": "job interrupted"}],
                "candidate": [{"devices": "0,1", "score": 0.8}],
            })
            with patch.object(schedule, "measure", return_value={"devices": "0,1", "score": 0.7}) as mock:
                results = schedule.benchmark_round(args, ["0,1"], {"baseline": (), "candidate": ("candidate",)},
                                                   pool, random.Random(42))
            self.assertEqual(mock.call_args.args[1], "baseline")
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(results["candidate"][0]["score"], 0.8)

    def test_pbt_picks_faster_eligible_donor_and_mutates_estimator(self):
        results = [{"score": 0.80, "throughput": [10]},
                   {"score": 0.79, "throughput": [12]},
                   {"score": 0.40, "throughput": [40]}]
        self.assertEqual([0, 1, 2], population.rank_trials(results))
        self.assertEqual([1, 0, 2], population.rank_trials(results, 0.02))
        founder = {"lr": 1e-6, "kl": .001, "clip": .2, "normalize": True, "estimator": "grpo"}
        self.assertEqual("rloo", population.perturb(founder, population.random.Random(42), ("rloo",))["estimator"])

    def test_pipeline_discovers_a_valid_faster_schedule(self):
        trace = {
            "placement": [0, 0, 1, 1], "placements": [[0, 1, 1, 0]],
            "durations": [{"F": 3, "I": 3, "W": 2}] * 4,
            "communication": {"F": 0.2, "I": 0.3}, "overlap_fraction": 0.7,
        }
        result = pipeline_search.discover(trace, 128, 42, 8, 8)
        best = result["best"]
        self.assertLess(best["makespan"], result["baseline"]["makespan"])
        self.assertTrue(all(peak <= 8 for peak in best["activation_peaks"].values()))
        entries = {(row["phase"], row["microbatch"], row["stage"]): row for row in best["timeline"]}
        for batch in range(8):
            for stage in range(4):
                row = [entries[phase, batch, stage] for phase in ("F", "I", "W")]
                self.assertLessEqual(row[0]["end"], row[1]["start"])
                self.assertLessEqual(row[1]["end"], row[2]["start"])
                if stage:
                    self.assertLessEqual(entries["F", batch, stage - 1]["end"], row[0]["start"])
                    self.assertLessEqual(row[1]["end"], entries["I", batch, stage - 1]["start"])
