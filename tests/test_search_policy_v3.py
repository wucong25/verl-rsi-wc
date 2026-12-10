from contextlib import nullcontext
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi import high_order_benchmark as benchmark
from rsi.qwen35_search import ACTOR, BASE, ROLLOUT, TRANSFORMER, candidates
from rsi.search_policy_v3 import Model, PolicyV3, kernel, physical

CONTEXT = {"cards": 16, "hbm_capacity_gib": 64, "weight_gib": 66, "model_layers": 40,
           "hidden_size": 2048, "num_experts": 256, "experts_per_token": 8,
           "h2d_gb_s": 40, "allreduce_algorithm_gb_s": 90, "sequence_tokens": 3072}
BASELINE = {"status": "ok", "throughput": 100, "tokens": 1000, "reward": .2,
            "hbm_gib": 50, "elapsed_seconds": 100, "gain": 0}


class HighOrderTest(unittest.TestCase):
    def test_numeric_neighborhood_includes_unseen_values(self):
        middle = BASE | {ROLLOUT + "gpu_memory_utilization": .5}
        far = BASE | {ROLLOUT + "gpu_memory_utilization": .1}
        self.assertGreater(kernel(BASE, middle, CONTEXT, 4, 1), kernel(BASE, far, CONTEXT, 4, 1))
        self.assertAlmostEqual(kernel(middle, middle, CONTEXT, 4, 1), 1.)

    def test_higher_order_kernel_represents_four_way_contrast(self):
        space, signs = [], []
        for bits in itertools.product((0, 1), repeat=4):
            space.append(BASE | {ACTOR + "param_offload": bool(bits[0]),
                                ROLLOUT + "gpu_memory_utilization": (.4, .6)[bits[1]],
                                TRANSFORMER + "recompute_method": ("uniform", "block")[bits[2]],
                                ROLLOUT + "tensor_model_parallel_size": (4, 8)[bits[3]]})
            signs.append((-1)**sum(bits))
        # A fourth-order parity contrast is annihilated by degree <=2 ANOVA.
        # Remove shared physical component by differencing order4 - order2.
        contrast = sum(signs[i]*signs[j]*(kernel(a,b,CONTEXT,4,1)-kernel(a,b,CONTEXT,2,1))
                       for i,a in enumerate(space) for j,b in enumerate(space))
        self.assertGreater(contrast, .01)

    def test_physical_features_and_missingness(self):
        resident = BASE | {ACTOR + "param_offload": False}
        self.assertNotEqual(physical(resident, CONTEXT), physical(resident, CONTEXT | {"hbm_capacity_gib": 32}))
        self.assertNotEqual(physical(BASE, CONTEXT), physical(BASE, CONTEXT | {"h2d_gb_s": 10}))
        self.assertNotEqual(physical(BASE, CONTEXT), physical(BASE, {}))

    def test_cv_uses_only_observations_and_has_all_orders(self):
        rows = [{"config": c, "result": {"gain": .01*i}} for i,c in enumerate(candidates()[:4])]
        model = Model(rows, CONTEXT)
        self.assertEqual(len(model.cv), 36)
        self.assertEqual({r["order"] for r in model.cv}, {1,2,3,4})
        self.assertEqual(model.audit()["training_rows"], 4)
        mean, sigma = model.predict(candidates()[6])
        self.assertGreaterEqual(sigma, 0)
        self.assertLess(abs(mean), 1)

    def test_random_shadow_model_does_not_change_random_choices(self):
        a = PolicyV3("random", candidates(), BASE, {}, 17, CONTEXT)
        b = PolicyV3("random", candidates(), BASE, {}, 17, {})
        for _ in range(3):
            ca, _ = a.propose(BASELINE)
            cb, _ = b.propose(BASELINE)
            self.assertEqual(ca, cb)
            a.observe(ca, BASELINE)
            b.observe(cb, BASELINE)

    def test_campaign_seals_predictions_and_rejects_tampering(self):
        calls = []
        def execute(stage, arm, config, timeout, snapshot):
            if arm.endswith("baseline"):
                return BASELINE
            directory = stage / arm
            mode = directory.parent.name
            step = int(directory.name.split("-")[-1])
            proposal = directory.parent / f"proposal-{step:03d}.json"
            self.assertTrue(proposal.exists())
            calls.append(arm)
            return BASELINE | {"throughput": 102, "elapsed_seconds": 80}
        with TemporaryDirectory() as temporary:
            stage = Path(temporary)
            context = stage / "context.json"
            context.write_text(json.dumps(CONTEXT))
            (stage / "run-arm.sh").write_text("frozen")
            args = SimpleNamespace(stage=stage, output=stage/"run", context=context,
                                   seed=17, trials=2, timeout=1500, total_seconds=1000)
            with patch.object(benchmark.adapter, "exclusive", return_value=nullcontext()), \
                    patch.object(benchmark.adapter, "code_snapshot", return_value={"sha":"fixed"}), \
                    patch.object(benchmark.adapter, "execute", side_effect=execute), patch("builtins.print"):
                benchmark.campaign(args)
                self.assertEqual(len(calls), 4)
                benchmark.campaign(args)
                self.assertEqual(len(calls), 4)
                result = benchmark.report(args.output)
                self.assertTrue(result["complete"])
                self.assertEqual(result["results"]["random"]["predictions"]["all_completed"]["count"], 2)
                path = args.output / "random/trial-001/observation.json"
                row = json.loads(path.read_text())
                row["forecast"]["predicted_gain"] = 100
                path.write_text(json.dumps(row))
                with self.assertRaisesRegex(ValueError, "Prediction changed"):
                    benchmark.report(args.output)


if __name__ == "__main__":
    unittest.main()
