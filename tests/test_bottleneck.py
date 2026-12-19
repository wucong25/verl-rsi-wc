import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi.analyze.bottleneck_analyzer import diagnose
from rsi.analyze.source_adapter import audit
from rsi.analyze.stage_memory import collect as collect_stage
from rsi.evaluate.search_metrics import ordering
from rsi.runtime.allocator_evidence import summarize
from rsi.runtime.runtime_collector import collect
from rsi.runtime import stage_telemetry
from rsi.plugins.registry import command
from rsi.search.strategy_manager import choose, expected_gain_per_second, tpe_score


class RuntimeDiagnosisTest(unittest.TestCase):
    def test_source_binding_requires_actual_symbol_and_tracks_digest(self):
        manifest = {"schema": 1, "adapter": "test", "bindings": [
            {"file": "worker.py", "symbol": "Worker.run", "config": "engine.limit"},
            {"file": "worker.py", "symbol": "Worker.missing", "config": "engine.unset"}]}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"worker.py").write_text("class Worker:\n    async def run(self): pass\n")
            rows = audit(root, {"engine": {"limit": 4}}, manifest)["bindings"]
            self.assertEqual((rows[0]["source_status"], rows[0]["line"], rows[0]["resolved_value"]),
                             ("located", 2, 4))
            self.assertEqual(rows[1]["source_status"], "symbol_missing")
            self.assertFalse(rows[1]["config_present"])
            manifest["bindings"][0]["sha256"] = rows[0]["source_sha256"]
            (root/"worker.py").write_text("class Worker:\n    async def run(self): return 1\n")
            self.assertEqual(audit(root, {}, manifest)["bindings"][0]["source_status"], "source_changed")

    def test_ordering_and_expected_gain(self):
        scores = ordering([(3, 5), (1, 2), (1, 3)])
        self.assertAlmostEqual(scores["pairwise_accuracy"], 2.5/3)
        self.assertGreater(scores["kendall_tau_b"], 0.)
        self.assertIsNone(ordering([(2, 3)])["pairwise_accuracy"])
        self.assertEqual(expected_gain_per_second(90, 100, 0, 10, 0), 0.)
        fast = expected_gain_per_second(110, 100, .05, 10, 0)
        self.assertAlmostEqual(expected_gain_per_second(110, 100, .05, 20, .5), fast/4)

    def test_allocator_windows_keep_device_and_counter_scope(self):
        first = dict(name="gen", device=1, step=2, start_us=10, end_us=20,
                     allocated_bytes=100, reserved_bytes=200)
        second = dict(first, device=2, allocated_bytes=60, reserved_bytes=70)
        rows = summarize([first, second])["stages"]
        self.assertEqual([(r["device"], r["allocated_peak_bytes"], r["reserved_peak_bytes"])
                          for r in rows], [(1, 100, 200), (2, 60, 70)])
        with self.assertRaises(ValueError):
            summarize([dict(first, reserved_bytes=99)])

    def test_microbatch_plan_is_scoped_to_actor_and_reaches_runtime_report(self):
        batches = [[1], [2, 3]]
        module = SimpleNamespace(prepare_micro_batches=lambda: (batches, None))
        stage_telemetry.patch_microbatch(module)
        with patch.object(stage_telemetry, "emit") as emit:
            self.assertIs(module.prepare_micro_batches()[0], batches)
            emit.assert_not_called()
            token = stage_telemetry.ACTIVE_STAGE.set("update_actor")
            try:
                self.assertIs(module.prepare_micro_batches()[0], batches)
            finally:
                stage_telemetry.ACTIVE_STAGE.reset(token)
            row = emit.call_args.args[0]
        with TemporaryDirectory() as directory:
            events = Path(directory)/"stage-events"
            events.mkdir()
            (events/"1.jsonl").write_text(json.dumps(row)+"\n")
            observation = collect(collect_stage(directory, ()))
        self.assertEqual(observation.metrics["actor_microbatch.batches_mean"].value, 2)
        self.assertEqual(observation.metrics["actor_microbatch.sequences_mean"].value, 3)

    def test_historical_rollout_and_missing_counters(self):
        path = Path(__file__).resolve().parents[1]/"reports/memory-v7/validation.json"
        row = json.loads(path.read_text(encoding="utf-8"))["search"]["rows"][3]["observation"]
        report = diagnose(collect(row))
        self.assertEqual(report["primary"]["stage"], "gen")
        self.assertIn("communication_exposed_ratio", report["missing"])
        self.assertTrue(report["primary"]["actions"])

    def test_memory_capacity_diagnosis_uses_attributed_stage_and_hardware_limit(self):
        row = dict(status="ok", step_seconds=100, phases={"gen": 70, "update_actor": 60},
                   hbm_gib=59, stage_hbm_gib={"gen": 45, "update_actor": 58})
        diagnosis = diagnose(collect(row), peak_limit_gib=62)
        primary = diagnosis["primary"]
        self.assertEqual(primary["cause"], "memory_capacity_bound")
        self.assertEqual(primary["stage"], "update_actor")
        self.assertEqual(primary["memory_headroom_gib"], 3)
        self.assertIn("recompute_layers", primary["axes"])
        self.assertIsNone(diagnosis["secondary"][0]["exposed_fraction"])
        self.assertEqual(diagnosis["secondary"][0]["stage_wall_fraction"], .7)
        row["stage_hbm_gib"] = {}
        self.assertEqual(diagnose(collect(row), 62)["primary"]["stage"], "unknown")
        self.assertEqual(diagnose(collect(row), 80)["primary"]["cause"], "dominant_stage")
        with self.assertRaises(ValueError):
            diagnose(collect(row), 0)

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

    def test_untrusted_local_prefers_matched_neighborhood_and_avoids_weak_bracket(self):
        def candidate(kv, predicted_seconds, safe=True):
            return {"config": {"kv_utilization": kv, "micro_tokens": 8192},
                    "blocked": False, "memory_safe_estimate": safe, "mutation_fields": ["kv_utilization"],
                    "anchor_measured_rate": 135, "predicted_seconds": predicted_seconds}

        def observed(kv, rate, matched=True, micro=8192, **result):
            return {"config": {"kv_utilization": kv, "micro_tokens": micro},
                    "result": dict(throughput=rate, matched=matched, **result)}

        winner = candidate(.24, 155)
        weak = candidate(.325, 140)
        unsafe = candidate(.26, 130, False)
        history = [observed(.25, 136), observed(.30, 133), observed(.35, 133.5),
                   observed(.32, 200, matched=False), observed(.33, 210, micro=7168)]
        completed = [observed(.30, 133, evolution_mode="adaptive_random", elapsed_seconds=1000)]
        choice, audit = choose([weak, winner, unsafe], history, completed, ["kv_utilization"],
                               dict, lambda _: True, 133., False, 8,
                               comparable=lambda result: result["matched"])
        self.assertEqual(choice, ("adaptive_local", winner))
        self.assertEqual(audit["matched_distinct_configs"], 4)
        records = {tuple(tuple(point) for point in row["neighbors"]): row
                   for row in audit["local_measured_evidence"].values()}
        self.assertTrue(records[((.30, 133), (.35, 133.5))]["weak_bracket"])
        self.assertEqual(records[((.25, 136),)]["rate_proxy"], 136)

        cheap = dict(candidate(.25, 160), prediction={"upper_peak_gib": 50})
        close = dict(candidate(.55, 140), prediction={"upper_peak_gib": 61})
        choice, _ = choose([close, cheap], [observed(.6, 133)], completed, ["kv_utilization"],
                           dict, lambda _: True, 133., False, 8,
                           comparable=lambda result: result["matched"])
        self.assertEqual(choice, ("adaptive_local", cheap))

    def test_efficiency_cli_is_registered(self):
        self.assertEqual(command("efficiency").module, "rsi.cli.efficiency")
