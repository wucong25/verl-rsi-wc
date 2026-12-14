import json
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

from test_architecture import specification, execute, ToyStrategy
from test_memory_constraints import config, context, observation, BASE
from rsi.analyze.physics import predict
from rsi.cli.physics import extended_space
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.knowledge.boundary import audit_rejections, probe_candidate
from rsi.search.physics import PhysicsPolicy


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.c = context()
        self.base = observation(self.c, BASE, peak=60)
        self.cfg = config(kv=.55, tp=8)

    def test_expanded_space_and_communication(self):
        space = extended_space(self.c, [BASE, BASE])
        self.assertEqual(len(space), 24)
        off, on = [predict(self.c, x) for x in space[:2]]
        self.assertLess(on["phases"]["update_actor"]["seconds"], off["phases"]["update_actor"]["seconds"])
        self.assertEqual(on["phases"]["gen"], off["phases"]["gen"])
        self.assertEqual(on["derived"]["micro_tokens"], 6144)
        self.assertLessEqual(on["derived"]["rollout_concurrency_per_replica"], 32)
        self.c["script"]["dynamic_batch"] = False
        with self.assertRaises(ValueError):
            extended_space(self.c, [BASE])

    def test_prefix_replay_and_local_scope(self):
        history = [self.base, observation(self.c, config(kv=.65), peak=58)]
        for kv in (.51, .52, .53):
            history.append(observation(self.c, config(kv=kv, tp=8), peak=50))
        model = EvolvingFeedbackModel(self.c, history)
        report = audit_rejections(model, 62)
        self.assertEqual(report["recorded_only"]["n"], 0)
        self.assertEqual(report["observed_support"]["n"], 4)
        self.assertGreater(report["observed_support"]["false_rejections"], 0)
        forecast = model.prediction(self.cfg)
        self.assertEqual(forecast["peak_interval"]["scope"], "local")
        self.assertEqual(forecast["peak_interval"]["samples"], 3)
        repeated = EvolvingFeedbackModel(self.c, history[:2]+[history[2]]*3)
        self.assertNotEqual(repeated.prediction(self.cfg)["peak_interval"]["scope"], "local")
        history.append(observation(self.c, self.cfg, peak=52) | dict(forecast=forecast))
        later = audit_rejections(EvolvingFeedbackModel(self.c, history), 62)
        self.assertEqual(report["examples"], later["examples"][:-1])
        self.assertEqual(later["recorded_only"]["n"], 1)

    def test_probe_guards(self):
        policy = PhysicsPolicy(self.c, [self.cfg], BASE, boundary=True)
        chosen, audit = policy.propose(self.base["result"])
        self.assertEqual(chosen, self.cfg)
        item = audit["ranking"][0]
        self.assertIn("probe", item)
        item["blocking_stages"] = ["aggregate"]
        item["prediction"]["upper_peak_gib"] = 63
        def score(rows):
            return probe_candidate(EvolvingFeedbackModel(self.c, rows), item, 62, audit["false_rejections"])
        self.assertIsNone(score([self.base]))
        rows = [self.base, observation(self.c, self.cfg, peak=55)]
        self.assertTrue(score(rows)["aggregate_exception"])
        for reason in ("oom_dominance", "gen", "activation_delta", "transition"):
            item["blocking_stages"] = ["aggregate", reason]
            self.assertIsNone(score(rows))
        item["blocking_stages"] = ["aggregate"]
        rows[-1]["result"]["status"] = "oom"
        self.assertIsNone(score(rows))

    def test_independent_budget_and_no_adoption(self):
        class ProbeStrategy(ToyStrategy):
            def propose(self, baseline):
                cfg, audit = super().propose(baseline)
                audit["route"] = "boundary_measurement"
                return cfg, audit
        with TemporaryDirectory() as temp:
            spec = replace(specification(temp), boundary=True,
                           context=dict(hardware=dict(capacity_gib=2), runtime=dict(safety_margin_gib=.1)))
            from rsi.plugins.targets.toy import ToyTarget
            from unittest.mock import patch
            with patch.object(ToyTarget, "prepare"):
                ledger = execute(spec, strategy=ProbeStrategy)
                self.assertEqual(ledger, execute(spec, strategy=ProbeStrategy))
            self.assertEqual(ledger["stop"], "boundary_failed_or_over_limit")
            self.assertEqual(len(ledger["turns"]), 2)
            self.assertEqual(ledger["incumbent_throughput"], 100)
            result = json.loads((spec.output/"trial-001/observation.json").read_text())["result"]
            self.assertTrue(result["measurement_only"] and result["boundary_probe"])
