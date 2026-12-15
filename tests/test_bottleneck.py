import json
from pathlib import Path
import unittest

from rsi.analyze.bottleneck_analyzer import diagnose
from rsi.runtime.runtime_collector import collect
from rsi.search.strategy_manager import choose, tpe_score


class RuntimeDiagnosisTest(unittest.TestCase):
    def test_historical_rollout_and_missing_counters(self):
        path = Path(__file__).resolve().parents[1]/"reports/memory-v7/validation.json"
        row = json.loads(path.read_text(encoding="utf-8"))["search"]["rows"][3]["observation"]
        report = diagnose(collect(row))
        self.assertEqual(report["primary"]["stage"], "gen")
        self.assertIn("communication_exposed_ratio", report["missing"])
        self.assertTrue(report["primary"]["actions"])

    def test_exposed_wall_fraction_requires_matched_basis(self):
        metric = {"value": .4, "source": "profiler", "basis": "step_wall_window"}
        metrics = {"communication_exposed_ratio": metric}
        report = diagnose(collect({"status": "ok"}, metrics))
        self.assertEqual(report["primary"]["cause"], "communication_bound")
        self.assertEqual(report["primary"]["exposed_fraction"], .4)
        metric["basis"] = "sum_of_rank_times"
        self.assertIsNone(diagnose(collect({"status": "ok"}, metrics))["primary"])
        metric["value"] = 1.4
        with self.assertRaises(ValueError):
            collect({"status": "ok"}, metrics)

    def test_strategy_excludes_unsafe_configs_and_uses_measured_budget(self):
        def candidate(value, safe=True):
            return {"config": {"max_seqs": value}, "blocked": False, "memory_safe_estimate": safe,
                    "mutation_fields": ["max_seqs"], "anchor_measured_rate": 10,
                    "predicted_seconds": 30, "score": value, "projected_rate": value}

        def observed(value, rate, arm=None):
            return {"config": {"max_seqs": value}, "result": {"throughput": rate,
                    "evolution_mode": arm, "elapsed_seconds": 100}}

        ranking = [candidate(256), candidate(512, False)]
        history = [observed(i, 10+i) for i in range(8)]
        completed = [observed(1, 10, "adaptive_random")]
        choice, audit = choose(ranking, history, completed, ["max_seqs"], dict, lambda _: True,
                               10., False, 8)
        self.assertEqual(choice, ("adaptive_local", ranking[0]))
        self.assertEqual(audit["outcomes"]["adaptive_random"], (1, 0., 100.))
        self.assertIn("adaptive_tpe", audit["indices"])
        self.assertNotIn("adaptive_physics", audit["indices"])
        self.assertGreater(tpe_score({"max_seqs": 256}, [{"max_seqs": 256}], [{"max_seqs": 32}], ["max_seqs"]),
                           tpe_score({"max_seqs": 32}, [{"max_seqs": 256}], [{"max_seqs": 32}], ["max_seqs"]))
