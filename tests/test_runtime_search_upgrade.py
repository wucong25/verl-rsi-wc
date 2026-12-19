import unittest
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from rsi.analyze.observed_dag import analyze_trace, chrome_trace, worker_trace
from rsi.analyze.bottleneck_analyzer import trace_hints
from rsi.analyze.scored_metrics import scored_metrics
from rsi.evaluate.pareto import frontier
from rsi.evaluate.fidelity import audit_proxy
from rsi.evaluate.search_metrics import paired_interval
from rsi.search.bayesian import GainPosterior, validate_prefix
from rsi.search.strategy_manager import choose
from rsi.plugins.hardware.cann_events import read_window


class RuntimeSearchUpgradeTest(unittest.TestCase):
    def test_trace_union_dependencies_and_missing_coverage(self):
        def event(identifier, kind, lane, start, end, after=()):
            return dict(id=identifier, kind=kind, source="fixture", phase="update_actor",
                        lane=lane, start_ns=start*10**9, end_ns=end*10**9, after=after)
        document = {"schema": 1, "clock_domain": "fixture",
                    "window_ns": [0, 10**10], "exclusive_lanes": ["compute"],
                    "events": [event("a", "compute", "compute", 1, 4),
                               event("b", "communication", "link", 2, 5),
                               event("c", "compute", "compute", 5, 7, ["b"])]}
        report = analyze_trace(document)
        self.assertEqual(report["observed_union_seconds"], 6)
        self.assertEqual(report["unobserved_seconds"], 4)
        self.assertEqual(report["active_seconds_by_kind"]["compute"], 5)
        self.assertEqual(report["chain_active_seconds"], 5)
        self.assertEqual(report["dependency_edges"], 2)
        hints = trace_hints(report)
        self.assertEqual(hints[0]["kind"], "compute")
        self.assertIsNone(hints[0]["exposed_fraction"])
        document["events"][2]["start_ns"] = 3*10**9
        with self.assertRaises(ValueError):
            analyze_trace(document)

    def test_worker_trace_and_chrome_binding(self):
        begin = {"event": "begin", "pid": 1, "span": "a", "stage": "gen", "time_ns": 10}
        end = begin | {"event": "end", "time_ns": 30}
        report = worker_trace([begin, end, begin | {"span": "unclosed"}])
        self.assertEqual(report["events"], 1)
        self.assertEqual(report["unclosed_spans"], 1)
        self.assertEqual(report["scope"], "trial_worker_boundary_coverage")
        trace = {"traceEvents": [dict(ph="X", cat="kernel", name="gemm", ts=1, dur=2, pid=1, tid=2),
                                  dict(ph="X", cat="kernel", name="unknown", ts=4, dur=2, pid=1, tid=2)]}
        mapping = {"clock_domain": "single_trace", "window_ns": [0, 10000],
                   "bindings": [dict(category="kernel", name="gemm", kind="compute",
                                     phase="update_actor", source="fixture")]}
        self.assertEqual(chrome_trace(trace, mapping)["events"], 1)

    def test_posterior_uncertainty_and_active_arm_safety(self):
        axes = ["kv_utilization"]
        rows = [({"kv_utilization": .25+i*.05}, 100+i) for i in range(4)]
        model = GainPosterior(rows, 100, axes)
        self.assertLess(model.predict({"kv_utilization": .25})[1], model.predict({"kv_utilization": .9})[1])
        self.assertFalse(validate_prefix(rows, 100, axes)["trusted"])
        def candidate(kv, safe):
            return dict(config={"kv_utilization": kv}, blocked=False, memory_safe_estimate=safe,
                        predicted_seconds=100, risk_heuristic=0., mutation_fields=[])
        history = [dict(config=shape, result=dict(throughput=rate)) for shape, rate in rows]
        completed = [dict(config=rows[0][0], result=dict(throughput=100, elapsed_seconds=100,
                                                       evolution_mode="adaptive_random"))]
        valid, unsafe = candidate(.5, True), candidate(.9, False)
        choice, audit = choose([valid, unsafe], history, completed, axes, dict, lambda _: True,
                               100., False, 4, comparable=lambda _: True, bayesian=True)
        self.assertEqual(choice, ("adaptive_bayesian", valid))
        self.assertFalse(audit["bayesian_validation"]["trusted"])
        self.assertEqual(len(audit["bayesian_acquisition"]), 1)

    def test_cann_db_window_joins_task_types_without_double_count(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"trace.db"
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE TASK (globalTaskId INTEGER,startNs INTEGER,endNs INTEGER,
                        deviceId INTEGER,globalPid INTEGER,contextId INTEGER,streamId INTEGER);
                    CREATE TABLE COMPUTE_TASK_INFO (globalTaskId INTEGER);
                    CREATE TABLE COMMUNICATION_TASK_INFO (globalTaskId INTEGER);
                    CREATE TABLE MEMCPY_INFO (globalTaskId INTEGER,memcpyOperation INTEGER);
                    CREATE TABLE ENUM_MEMCPY_OPERATION (id INTEGER,name TEXT);
                    INSERT INTO TASK VALUES (1,0,10,0,1,1,1),(2,5,20,0,1,1,2),(3,20,30,0,1,1,3);
                    INSERT INTO COMPUTE_TASK_INFO VALUES (1);
                    INSERT INTO COMMUNICATION_TASK_INFO VALUES (2),(2);
                    INSERT INTO MEMCPY_INFO VALUES (3,1);
                    INSERT INTO ENUM_MEMCPY_OPERATION VALUES (1,'host to device');
                """)
                db.commit()
            report = read_window(path, 0, 30)
            self.assertEqual(report["events"], 3)
            self.assertAlmostEqual(report["observed_union_seconds"], 30e-9)
            self.assertAlmostEqual(report["active_seconds_by_kind"]["communication"], 15e-9)
            self.assertAlmostEqual(report["active_seconds_by_kind"]["h2d"], 10e-9)
            with self.assertRaises(ValueError):
                read_window(path, 0, 30, limit=2)

    def test_scored_source_metrics_include_weight_sync_and_quality(self):
        fixed = {f"timing_s/{phase}": 1. for phase in ("gen", "update_actor", "old_log_prob", "ref")}
        rows = [fixed | {"timing_s/update_weights": 18., "timing_s/adv": .5, "rollout_corr/kl": .02},
                fixed | {"timing_s/update_weights": 20., "timing_s/adv": .7, "rollout_corr/kl": .03}]
        report = scored_metrics(rows)
        self.assertEqual(report["phases"]["weight_sync"], 19.)
        self.assertEqual(report["phase_sources"]["weight_sync"], "timing_s/update_weights")
        self.assertEqual(report["quality_metrics"]["rollout_corr/kl"], {"mean": .025, "max": .03, "steps": 2})
        self.assertNotIn("actor/ppo_kl", report["quality_metrics"])

    def test_pareto_repeat_and_paired_uncertainty(self):
        def point(identity, throughput, memory, reward=.2, step=1):
            return dict(identity=identity, result=dict(throughput=throughput, hbm_gib=memory,
                                                       reward=reward, step_seconds=step))
        report = frontier([point("baseline", 100, 50), point("balanced", 110, 40),
                           point("balanced", 112, 42), point("fast", 120, 55),
                           point("dominated", 99, 60)])
        self.assertEqual({row["identity"] for row in report["points"]}, {"balanced", "fast"})
        balanced = next(row for row in report["points"] if row["identity"] == "balanced")
        self.assertEqual((balanced["measurements"], balanced["throughput"], balanced["hbm_gib"]), (2, 111, 42))
        interval = paired_interval([-.02, .04], resamples=1000)
        self.assertTrue(interval["small_sample_exploratory"])
        self.assertFalse(interval["positive_lower_bound"])

    def test_short_prefix_is_evaluated_chronologically_and_never_credits_savings(self):
        rows = [dict(identity=str(i), proxy_rate=100+i, full_rate=(100+i)*1.02) for i in range(9)]
        report = audit_proxy(rows, baseline_rate=100.)
        self.assertEqual(report["prefix_validation_samples"], 5)
        self.assertTrue(report["promotion_gate_passed"])
        self.assertIsNone(report["realized_pilot_savings"])
        self.assertFalse(audit_proxy(rows[:6], baseline_rate=100.)["promotion_gate_passed"])
