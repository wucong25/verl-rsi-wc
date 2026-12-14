import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from rsi.analyze.inputs import task_id
from rsi.analyze.physics import predict
from rsi.cli.evolve import evolve
from rsi.evaluate.checks import performance_checks
from rsi.knowledge.evolution import EvolvingFeedbackModel, experts
from rsi.plugins.targets.verl.qwen35 import BASE, ACTOR, ROLLOUT, candidates

ROOT = Path(__file__).resolve().parents[1]


def context():
    return json.loads((ROOT/"examples/physics-qwen35.json").read_text())


def observation(c, config, seconds=100, peak=40):
    return {"task_id": task_id(c), "config": config, "result": {
        "status": "ok", "step_seconds": seconds, "hbm_gib": peak,
        "tokens": 100, "throughput": 10, "reward": .5, "elapsed_seconds": 500}}


class EvolutionTest(unittest.TestCase):
    def test_prefix_freeze_resume_and_recorded_provenance(self):
        c = context()
        records = [observation(c, BASE)]
        for config in candidates()[:4]:
            model = EvolvingFeedbackModel(c, records)
            forecast = model.prediction(config)
            frozen = copy.deepcopy(forecast)
            row = observation(c, config)
            row["forecast"] = forecast
            records.append(row)
            self.assertEqual(forecast, frozen)
        model = EvolvingFeedbackModel(c, records)
        self.assertEqual(model.selection("step")["recorded_samples"], 4)
        self.assertEqual(model.prediction(BASE), EvolvingFeedbackModel(c, json.loads(json.dumps(records))).prediction(BASE))
        for row in records[1:]:
            row["forecast_origin"] = "retrospective_prefix_replay"
        self.assertEqual(EvolvingFeedbackModel(c, records).selection("step")["recorded_samples"], 0)

    def test_constant_wins_flat_timing_and_disables_ranking(self):
        c = context()
        configs = [BASE, BASE | {ROLLOUT+"tensor_model_parallel_size": 4},
                   BASE | {ACTOR+"param_offload": False}, BASE | {"cpu_optimizer_fraction": 0.}]
        model = EvolvingFeedbackModel(c, [observation(c, v) for v in configs])
        self.assertEqual(model.selection("step")["selected"], "constant")
        self.assertFalse(model.validation()["ranking_trusted"])
        self.assertEqual(model.prediction(BASE)["step_seconds"], 100)
        self.assertEqual(model.selection("step")["recorded_samples"], 0)

    def test_oom_censored_exact_block_unknown_stage_no_fake_speed(self):
        c = context()
        failed = BASE | {ACTOR+"param_offload": False}
        rows = [observation(c, BASE), {"task_id": task_id(c), "config": failed,
            "result": {"status": "oom", "oom_kind": "device", "oom_stage": "unknown", "hbm_gib": 63.8}}]
        model = EvolvingFeedbackModel(c, rows)
        forecast = model.prediction(failed)
        self.assertGreater(forecast["upper_peak_gib"], c["hardware"]["capacity_gib"])
        self.assertEqual(forecast["calibration_samples"]["peak"], 1)
        self.assertEqual(model.selection("step")["samples"], 0)
        self.assertTrue(all(v["measured_stage_samples"] == 0 for v in forecast["stage_memory"].values()))

    def test_regime_residual_does_not_mix_opposite_offload(self):
        c = context()
        a = BASE | {ACTOR+"param_offload": True}
        b = BASE | {ACTOR+"param_offload": False}
        pa, pb = predict(c, a), predict(c, b)
        rows = [observation(c, a, peak=pa["peak_gib"]+1), observation(c, b, peak=pb["peak_gib"]+8)]
        # Use timings-only anchor to isolate calibration from the quality gate.
        for row in rows:
            row["result"].pop("tokens")
        model = EvolvingFeedbackModel(c, rows)
        self.assertAlmostEqual(experts(model, pa, "peak")["regime"], pa["peak_gib"]+1)
        self.assertAlmostEqual(experts(model, pb, "peak")["regime"], pb["peak_gib"]+8)

    def test_no_future_result_changes_earlier_forecast(self):
        c = context()
        prefix = [observation(c, BASE)]
        cfg = candidates()[0]
        before = EvolvingFeedbackModel(c, prefix).prediction(cfg)
        for actual in (1, 10000):
            history = prefix + [observation(c, cfg, seconds=actual)]
            # A later result changes the next revision, never the prefix model.
            self.assertNotEqual(EvolvingFeedbackModel(c, history).revision, before["evolution"]["revision"])
            self.assertEqual(EvolvingFeedbackModel(c, history[:1]).prediction(cfg), before)

    def test_context_and_invalid_measurements_fail_closed(self):
        c = context()
        row = observation(c, BASE)
        altered = copy.deepcopy(c)
        altered["hardware"]["h2d_gb_s"] *= 2
        with self.assertRaises(ValueError):
            EvolvingFeedbackModel(altered, [row])
        row["result"]["step_seconds"] = float("inf")
        with self.assertRaises(ValueError):
            EvolvingFeedbackModel(c, [row])

    def test_failed_quality_trains_speed_and_memory_with_comparable_work(self):
        c = context()
        anchor = observation(c, BASE)
        bad = observation(c, candidates()[0], seconds=1, peak=1)
        bad["result"]["reward"] = 0
        model = EvolvingFeedbackModel(c, [anchor, bad])
        self.assertEqual(model.prediction(BASE)["calibration_samples"]["step"], 2)
        self.assertEqual(model.selection("peak")["samples"], 1)
        self.assertFalse(performance_checks(62).evaluate(bad["result"], anchor["result"]).passed)
        self.assertTrue(performance_checks(62, require_reward=False).evaluate(bad["result"], anchor["result"]).passed)
        bad["result"]["tokens"] = 90
        self.assertFalse(performance_checks(62, require_reward=False).evaluate(bad["result"], anchor["result"]).passed)
        self.assertEqual(EvolvingFeedbackModel(c, [anchor, bad]).prediction(BASE)["calibration_samples"]["step"], 1)

    def test_import_consistency_and_no_evidence_overwrite(self):
        c = context()
        with TemporaryDirectory() as temp:
            run, output = Path(temp)/"run", Path(temp)/"output"
            run.mkdir()
            protocol = {"context": c, "base": BASE, "task_id": task_id(c), "space": candidates(), "seed": 1}
            files = {"protocol.json": protocol, "complete.json": {"complete": True, "integrity": True, "attempts": 0},
                     "reference.json": observation(c, BASE)["result"], "history.json": {"task_id": task_id(c), "records": []}}
            for name, value in files.items():
                (run/name).write_text(json.dumps(value))
            report = evolve(run, output)
            self.assertEqual(report["table"], [])
            self.assertTrue((output/"next-proposal.json").exists())
            with self.assertRaises(ValueError):
                evolve(run, run/"overwrite")
            files["complete.json"]["attempts"] = 1
            (run/"complete.json").write_text(json.dumps(files["complete.json"]))
            with self.assertRaises(ValueError):
                evolve(run, output)
            trial = run/"trial-001"
            trial.mkdir()
            row = observation(c, BASE | {ROLLOUT+"gpu_memory_utilization": .4})
            (trial/"observation.json").write_text(json.dumps(row))
            files["history.json"]["records"] = [row]
            (run/"history.json").write_text(json.dumps(files["history.json"]))
            report = evolve(run, output)
            self.assertEqual(len(report["table"]), 1)
            saved = json.loads((output/"history.json").read_text())
            self.assertEqual(saved["records"][0]["forecast_origin"], "retrospective_prefix_replay")
            files["history.json"]["records"][0]["result"]["step_seconds"] = 999
            (run/"history.json").write_text(json.dumps(files["history.json"]))
            with self.assertRaises(ValueError):
                evolve(run, output)


if __name__ == "__main__":
    unittest.main()
