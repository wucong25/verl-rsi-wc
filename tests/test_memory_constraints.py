import unittest

from test_stage_recovery import context, observation, BASE
from rsi.analyze.physics import predict
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.plugins.targets.verl.qwen35 import ROLLOUT, TRANSFORMER
from rsi.search.physics import PhysicsPolicy


def config(method="uniform", layers=1, kv=.4, tp=4):
    return BASE | {TRANSFORMER+"recompute_method": method,
                   TRANSFORMER+"recompute_num_layers": layers,
                   ROLLOUT+"gpu_memory_utilization": kv,
                   ROLLOUT+"tensor_model_parallel_size": tp}


class MemoryConstraints(unittest.TestCase):
    def setUp(self):
        self.c = context()
        self.probe = observation(self.c, config(), peak=46.65625)
        self.probe["result"].update(measurement_only=True, missing_stages=[],
            stage_hbm_gib=dict(parameter_load=36.1416, gen=38.17375, update_actor=42.3671875))

    def test_activation_accounting(self):
        def parts(method, count):
            raw = predict(self.c, config(method, count))
            for rank, split in zip(raw["memory"]["update_actor"]["ranks"], raw["derived"]["activation_gib_by_pp"]):
                self.assertAlmostEqual(sum(split.values()), rank["components_gib"]["activations"])
            return raw["derived"]["activation_gib_by_pp"][0]
        self.assertGreater(parts("block", 1)["retained"], parts("block", 12)["retained"])
        self.assertEqual(parts("uniform", 1)["retained"], 0)
        self.assertGreater(parts("uniform", 4)["temporary"], parts("uniform", 1)["temporary"])
        self.assertLess(parts("uniform", 4)["checkpoints"], parts("uniform", 1)["checkpoints"])

    def test_pre_failure_veto(self):
        # No OOM evidence in the prefix.
        model = EvolvingFeedbackModel(self.c, [self.probe])
        bad = model.prediction(config("block"))
        self.assertGreater(bad["memory_bounds_gib"]["activation_delta"], 62)
        self.assertAlmostEqual(bad["transition"]["reserve_gib"], 4.2890625)
        self.assertEqual(model.prediction(config(tp=8))["transition"]["samples"], 0)
        self.assertLess(model.prediction(config("block", 16))["upper_peak_gib"], 62)
        self.probe["result"]["missing_stages"] = ["gen"]
        self.assertEqual(EvolvingFeedbackModel(self.c, [self.probe]).prediction(config())["transition"]["samples"], 0)

    def test_censored_dominance(self):
        row = observation(self.c, config("block", 16))
        row["result"] = dict(status="oom", oom_kind="device", oom_stage="update_actor")
        def bounds(candidate):
            return EvolvingFeedbackModel(self.c, [row]).prediction(candidate)["memory_bounds_gib"]
        self.assertIn("oom_dominance", bounds(config("block", 14, .35)))
        self.assertNotIn("oom_dominance", bounds(config("block", 18)))
        self.assertNotIn("oom_dominance", bounds(config("block", 14, tp=8)))
        row["result"]["oom_stage"] = "unknown"
        self.assertNotIn("oom_dominance", bounds(config("block", 14, .35)))
        self.assertIn("oom_dominance", bounds(config("block", 14, .45)))
        policy = PhysicsPolicy(self.c, [config("block", 14, .45)], BASE, records=[row])
        chosen, audit = policy.propose(observation(self.c, BASE)["result"])
        self.assertIsNone(chosen)
        self.assertIn("oom_dominance", audit["ranking"][0]["blocking_stages"])
        row["result"]["oom_kind"] = "unknown"
        self.assertNotIn("oom_dominance", bounds(config("block", 14, .45)))
