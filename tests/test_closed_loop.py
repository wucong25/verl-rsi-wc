import unittest

from test_stage_recovery import context, observation, BASE, candidates
from rsi.cli.efficiency import evaluate, ordering
from rsi.search.recovery import choose
from rsi.search.physics import PhysicsPolicy
from rsi.knowledge.evolution import EvolvingFeedbackModel


class ClosedLoopTest(unittest.TestCase):
    def setUp(self):
        self.c = context()
        self.base = observation(self.c, BASE)
        self.space = candidates()
        self.p = dict(context=self.c, task_id=self.base["task_id"], base=BASE, space=self.space)

    def probe(self, config, peak=40):
        row = observation(self.c, config)
        row["result"].update(measurement_only=True, missing_stages=[],
                             stage_hbm_gib=dict(parameter_load=32, gen=peak, update_actor=36))
        return row

    def test_stage_veto_and_no_timing_leak(self):
        row = self.probe(self.space[0], 63)
        row["result"]["elapsed_seconds"] = 100000
        def predict(row):
            _, audit = PhysicsPolicy(self.c, self.space[:1], BASE, records=[row]).propose(self.base["result"])
            return audit["ranking"][0]
        a = predict(row)
        self.assertIn("gen", a["blocking_stages"])
        self.assertFalse(a["memory_safe_estimate"])
        self.assertLess(a["prediction"]["aggregate_upper_gib"], 62)
        row["result"]["elapsed_seconds"] = 500
        row["result"]["stage_hbm_gib"]["gen"] = 39
        b = predict(row)
        self.assertTrue(b["memory_safe_estimate"])
        self.assertEqual(a["predicted_seconds"], b["predicted_seconds"])

    def test_adaptive_updates_and_safe_retest(self):
        probes = [self.probe(self.space[0])]
        first, audit = choose(self.p, self.base["result"], [], probes)
        self.assertNotEqual(first["config"], probes[0]["config"])
        probes.append(dict(self.probe(first["config"]), **first))
        second, updated = choose(self.p, self.base["result"], [], probes)
        self.assertNotEqual(audit["revision"], updated["revision"])
        self.assertNotIn(second["config"], [p["config"] for p in probes])
        retest, _ = choose(self.p, self.base["result"], [], probes, final=True)
        self.assertIn(retest["config"], [p["config"] for p in probes])
        self.assertEqual(retest["route"], "retest_measured_rate")
        for r in probes:
            r["result"]["missing_stages"] = ["gen"]
        self.assertIsNone(choose(self.p, self.base["result"], [], probes, final=True)[0])

    def test_prospective_cost_horizon_and_tamper(self):
        rows = [self.probe(self.space[0])]
        rows[0]["result"]["throughput"] = 1000
        row = observation(self.c, self.space[1])
        row["forecast"] = EvolvingFeedbackModel(self.c, [self.base]+rows).prediction(row["config"])
        row.update(forecast_origin="pre_run")
        row["result"]["throughput"] = 11
        rows.extend([row, dict(observation(self.c, self.space[2]), result=dict(status="oom",elapsed_seconds=100))])
        report = evaluate(self.c, self.base, [], rows, reference_rate=12)
        self.assertEqual(report["ordering"]["pairs"], 1)
        self.assertAlmostEqual(report["gain_auc_seconds"], 10)
        self.assertEqual(report["time_to_percent_s"]["7"], 1000)
        self.assertEqual(report["oom_rate"], 1/3)
        self.assertAlmostEqual(report["relative_regret"], 1/12)
        self.assertEqual(evaluate(self.c, self.base, [], rows, horizon=900)["gain"], 0)
        row["forecast"]["step_seconds"] += 1
        self.assertEqual(evaluate(self.c, self.base, [], rows)["verified_eligible"], 0)

    def test_ranking_ties(self):
        self.assertIsNone(ordering([(1, 2)]*5)["spearman"])
        self.assertIsNone(ordering([(1, 1), (2, 2), (3, 3), (3, 4)])["top_k_recall"])
        scores = ordering([(i, -i) for i in range(6)])
        self.assertAlmostEqual(scores["spearman"], -1)
        self.assertEqual(scores["top_k_recall"], 0)

    def test_equal_cost_comparison(self):
        from rsi.evaluate.search_metrics import compare_curves
        summary = compare_curves({"a":[dict(seconds=2,gain=.1),dict(seconds=10,gain=.2)],
                                  "b":[dict(seconds=5,gain=.5)]})
        self.assertEqual(summary["common_seconds"],5)
        self.assertAlmostEqual(summary["scores"]["a"]["time_weighted_gain"],.06)
        self.assertEqual(summary["scores"]["b"]["time_weighted_gain"],0)

    def test_device_oom_counted_separately_from_uncensored_error(self):
        row = observation(self.c, self.space[0])
        f = EvolvingFeedbackModel(self.c, [self.base]).prediction(row["config"])
        row.update(forecast_origin="pre_run", forecast=f,
                   result=dict(status="oom",oom_kind="device",hbm_gib=63.,elapsed_seconds=10))
        report = evaluate(self.c, self.base, [], [row])
        self.assertEqual(report["safety"]["device_oom_rate"], 1.)
        self.assertAlmostEqual(report["safety"]["max_sampled_excess_gib"],63.-f["upper_peak_gib"])
        self.assertEqual(report["memory"]["peak"]["n"],0)
