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
