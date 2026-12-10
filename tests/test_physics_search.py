import copy
import json
from contextlib import nullcontext
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi import physics_search
from rsi.physics_inputs import apply_candidate, model_profile, task_id, tensor_inventory
from rsi.physics_model import communication, predict
from rsi.physics_policy import FeedbackModel, PhysicsPolicy, classify_oom
from rsi.qwen35_search import ACTOR, BASE, ROLLOUT, TRANSFORMER, audit_config, candidates

ROOT = Path(__file__).resolve().parents[1]


def context():
    return json.loads((ROOT / "examples/physics-qwen35.json").read_text())


def baseline():
    c = context()
    p = predict(c, BASE)
    return {"status": "ok", "throughput": p["throughput"], "tokens": p["tokens_per_step"]*2,
            "tokens_per_step": p["tokens_per_step"], "step_seconds": p["step_seconds"],
            "hbm_gib": p["peak_gib"], "reward": .2, "elapsed_seconds": 900,
            "phases": {k: p["phases"][k]["seconds"] for k in p["critical_phases"]}}


class PhysicsTest(unittest.TestCase):
    def test_header_inventory_reads_shapes_and_actual_bytes(self):
        with TemporaryDirectory() as temp:
            info = {"model.layers.0.mlp.experts.gate_up_proj": {"shape": [4, 8, 8], "dtype": "BF16", "data_offsets": [0,512]}}
            header = json.dumps(info).encode()
            (Path(temp)/"one.safetensors").write_bytes(struct.pack("<Q", len(header))+header+b"\0"*512)
            tensors, sources = tensor_inventory(temp)
            self.assertEqual(next(iter(tensors.values()))["parameters"], 256)
            self.assertEqual(next(iter(tensors.values()))["bytes"], 512)
            self.assertEqual(len(sources), 1)

    def test_dense_and_moe_active_parameters_differ(self):
        c = context()
        p = predict(c, BASE)
        total = sum(sum(g.values()) for g in c["model"]["layer_parameters"])
        self.assertLess(p["derived"]["active_parameters"], total/5)
        c["model"]["topk"] *= 2
        q = predict(c, BASE)
        self.assertGreater(q["phases"]["update_actor"]["flops"], p["phases"]["update_actor"]["flops"])
        self.assertEqual(q["memory"]["parameter_load"], p["memory"]["parameter_load"])

    def test_recompute_reduces_activation_and_increases_flops(self):
        c = context()
        full = predict(c, BASE)
        low = predict(c, BASE | {TRANSFORMER+"recompute_method": "block", TRANSFORMER+"recompute_num_layers": 1})
        self.assertGreater(full["phases"]["update_actor"]["flops"], low["phases"]["update_actor"]["flops"])
        self.assertLess(full["memory"]["update_actor"]["peak_gib"], low["memory"]["update_actor"]["peak_gib"])

    def test_kv_engine_budget_and_gqa_replication(self):
        c = context()
        a = predict(c, BASE)
        b = predict(c, BASE | {ROLLOUT+"gpu_memory_utilization": .4})
        self.assertAlmostEqual(a["derived"]["cache_budget_gib"]-b["derived"]["cache_budget_gib"], 12.8)
        small = predict(c, BASE | {ROLLOUT+"tensor_model_parallel_size": 4})
        self.assertEqual(a["derived"]["kv_bytes_per_token_per_rank"], small["derived"]["kv_bytes_per_token_per_rank"])
        self.assertGreater(a["derived"]["recurrent_bytes_per_sequence_per_rank"], 0)
        self.assertLess(a["derived"]["rollout_replicas"], small["derived"]["rollout_replicas"])

    def test_reference_layout_independent_of_actor_candidate(self):
        c = context()
        a = predict(c, BASE)
        b = predict(c, BASE | {ACTOR+"tensor_model_parallel_size": 4})
        ma = a["memory"]["update_actor"]["ranks"][0]["components_gib"]
        mb = b["memory"]["update_actor"]["ranks"][0]["components_gib"]
        self.assertEqual(ma["reference_weights"], mb["reference_weights"])
        self.assertNotEqual(ma["actor_weights"], mb["actor_weights"])

    def test_memory_is_phase_max_not_sum(self):
        a = predict(context(), BASE)
        self.assertEqual(a["peak_gib"], max(row["peak_gib"] for row in a["memory"].values()))
        for phase in a["memory"].values():
            for rank in phase["ranks"]:
                self.assertAlmostEqual(rank["peak_gib"], sum(rank["components_gib"].values()))
        self.assertAlmostEqual(a["step_seconds"], sum(a["phases"][k]["seconds"] for k in a["critical_phases"]))

    def test_offload_affects_residency_and_h2d(self):
        c = context()
        a = predict(c, BASE)
        b = predict(c, BASE | {ACTOR+"param_offload": False})
        self.assertGreater(b["memory"]["gen"]["peak_gib"], a["memory"]["gen"]["peak_gib"])
        c["hardware"]["h2d_gb_s"] /= 4
        slow = predict(c, BASE)
        self.assertGreater(slow["phases"]["update_actor"]["seconds"], a["phases"]["update_actor"]["seconds"])

    def test_algorithm_bandwidth_not_double_counted(self):
        hw = {"collectives": [{"operation": "all_reduce", "group": 8, "payload_bytes": 1e9,
                                "algorithm_gb_s": 10, "latency_us": 0}]}
        self.assertAlmostEqual(communication(hw, "all_reduce", 8, 1e9, 2, set()), .2)

    def test_cpu_optimizer_not_confused_with_between_phase_offload(self):
        c = context()
        cpu = predict(c, BASE)
        gpu = predict(c, BASE | {"cpu_optimizer_fraction":0.})
        self.assertGreater(gpu["memory"]["update_actor"]["peak_gib"], cpu["memory"]["update_actor"]["peak_gib"])
        # Engine optimizer offload still removes those states during rollout.
        self.assertEqual(gpu["memory"]["gen"]["peak_gib"], cpu["memory"]["gen"]["peak_gib"])

    def test_shape_measured_compute_replaces_scalar_prior(self):
        c = context()
        original = predict(c, BASE)
        c["hardware"]["gemm_samples"] = [{"shape":[8192,1024,2048], "tflops":50}]
        changed = predict(c, BASE)
        self.assertAlmostEqual(changed["phases"]["update_actor"]["components"]["compute_floor_s"],
                               2*original["phases"]["update_actor"]["components"]["compute_floor_s"])

    def test_invalid_layout_and_unknown_override_rejected(self):
        with self.assertRaises(ValueError):
            predict(context(), {"tp": 3})
        with self.assertRaises(ValueError):
            predict(context(), {"speculative_tokens": 5})
        with self.assertRaises(ValueError):
            apply_candidate(context()["script"], {"tp":2, ACTOR+"tensor_model_parallel_size":4})

    def test_expanded_launch_audit_keeps_workload_frozen(self):
        before = BASE | {ACTOR+"tensor_model_parallel_size":2, "algorithm.adv_estimator":"grpo"}
        config = {ACTOR+"tensor_model_parallel_size":4}
        after = before | config
        self.assertIn(ACTOR+"tensor_model_parallel_size", audit_config(before, after, config, physics_search.LAUNCH_FIELDS))
        after["algorithm.adv_estimator"] = "gae"
        with self.assertRaises(ValueError):
            audit_config(before, after, config, physics_search.LAUNCH_FIELDS)
        with self.assertRaises(ValueError):
            audit_config(before, before, {"algorithm.adv_estimator":"grpo"}, physics_search.LAUNCH_FIELDS)

    def test_actual_composition_must_match_model_before_training(self):
        c = context()
        expected = apply_candidate(c["script"], {ACTOR+"tensor_model_parallel_size":4})
        with patch.object(physics_search, "script_profile", return_value=expected):
            physics_search.validate_composed(c, {ACTOR+"tensor_model_parallel_size":4}, {})
        with patch.object(physics_search, "script_profile", return_value=expected | {"ref_tp":4}):
            with self.assertRaises(ValueError):
                physics_search.validate_composed(c, {ACTOR+"tensor_model_parallel_size":4}, {})

    def test_equivalent_override_aliases_do_not_repeat_experiments(self):
        with self.assertRaises(ValueError):
            PhysicsPolicy(context(), [{"tp":4}, {ACTOR+"tensor_model_parallel_size":4}], BASE)

    def test_long_oom_stack_and_ambiguous_pid(self):
        log = 'Traceback (most recent call last):\n  File "x.py", line 1, in update_actor\n' + 'x'*10000 + '\nRuntimeError: NPU out of memory'
        self.assertEqual(classify_oom(log)["oom_stage"], "update_actor")
        mixed = '(Worker pid=1) '+log.replace('\n', '\n(Worker pid=1) ')
        mixed += '\n(Worker pid=2) Traceback (most recent call last):\n(Worker pid=2) File "x", line 2, in generate_sequences\n(Worker pid=2) NPU out of memory'
        self.assertEqual(classify_oom(mixed)["oom_stage"], "unknown")
        self.assertEqual(classify_oom('host out of memory')["oom_kind"], "unknown")

    def test_feedback_requires_same_task_and_does_not_invent_stage_peaks(self):
        c = context()
        records = [{"task_id":task_id(c), "config":BASE, "result":baseline()}]
        model = FeedbackModel(c, records)
        prediction = model.prediction(BASE)
        self.assertEqual(prediction["calibration_samples"]["peak"], 1)
        self.assertTrue(all(v["measured_stage_samples"] == 0 for v in prediction["stage_memory"].values()))
        c["hardware"]["h2d_gb_s"] += 1
        with self.assertRaises(ValueError):
            FeedbackModel(c, records)

    def test_oom_is_censored_not_speed_or_memory_training_target(self):
        c = context()
        model = FeedbackModel(c, [{"task_id":task_id(c), "config":BASE,
                                   "result":{"status":"oom", "hbm_gib":64, "step_seconds":1}}])
        p = model.prediction(BASE)
        self.assertEqual(p["calibration_samples"]["step"], 0)
        self.assertEqual(p["calibration_samples"]["peak"], 0)

    def test_prospective_gate_disables_bad_predictions(self):
        c, b = context(), baseline()
        records = []
        for conf in candidates()[:3]:
            records.append({"task_id":task_id(c), "config":conf, "result":b,
                            "forecast":{"validation_forecasts":{"global":b['step_seconds']*2,
                               "local":b['step_seconds']*3, "constant":b['step_seconds']}}})
        audit = FeedbackModel(c, records).validation()
        self.assertFalse(audit["local_enabled"])
        self.assertFalse(audit["ranking_trusted"])

    def test_sealed_forecast_and_deterministic_history(self):
        c, b = context(), baseline()
        engine = PhysicsPolicy(c, candidates(), BASE, 5)
        conf, audit = engine.propose(b)
        before = copy.deepcopy(audit)
        chosen = next(row for row in audit["ranking"] if row["selected"])
        engine.observe(conf, b, chosen["prediction"])
        b["throughput"] = 1
        self.assertEqual(before, audit)
        self.assertNotEqual(engine.observed[0]["result"]["throughput"], 1)
        restored = PhysicsPolicy(c, candidates(), BASE, 5, engine.observed)
        self.assertEqual(engine.propose(baseline()), restored.propose(baseline()))

    def test_no_feasible_candidate_never_forces_a_training_probe(self):
        c = context()
        c["runtime"]["memory_uncertainty_gib"] = 100
        conf, audit = PhysicsPolicy(c, candidates(), BASE).propose(baseline())
        self.assertIsNone(conf)
        self.assertEqual(audit["route"], "needs_memory_measurement_or_smaller_candidates")

    def test_campaign_seals_counts_failures_and_resumes(self):
        with TemporaryDirectory() as temp:
            stage = Path(temp)
            (stage/"run-arm.sh").write_text("frozen")
            context_path = stage/"context.json"
            context_path.write_text(json.dumps(context()))
            calls = []
            def execute(stage, arm, config, timeout, snapshot, **kwargs):
                directory = stage/arm
                directory.mkdir(parents=True)
                if arm.endswith("baseline"):
                    return baseline() | {"elapsed_seconds":100}
                index = directory.name.split("-")[-1]
                self.assertTrue((directory.parent/f"proposal-{index}.json").exists())
                calls.append(config)
                return {"status":"oom", "elapsed_seconds":80, "hbm_gib":63.9, "oom_kind":"device", "oom_stage":"unknown"}
            args = SimpleNamespace(stage=stage, output=stage/"campaign", context=context_path,
                                   trials=2, timeout=120, total_seconds=1000, seed=3, history=None)
            original_load = physics_search.load_document
            def load(path):
                if Path(path) == stage/"baseline/resolved.yaml":
                    return {}
                return original_load(path)
            with patch.object(physics_search.adapter, "exclusive", return_value=nullcontext()), \
                 patch.object(physics_search.adapter, "code_snapshot", return_value={"source":"frozen"}), \
                 patch.object(physics_search.adapter, "execute", side_effect=execute), \
                 patch.object(physics_search, "load_document", side_effect=load), \
                 patch.object(physics_search, "verify_stage_context"), patch("builtins.print"):
                physics_search.campaign(args)
                physics_search.campaign(args)
            complete = json.loads((stage/"campaign/complete.json").read_text())
            self.assertEqual(len(calls), 2)
            self.assertEqual(complete["seconds"], 260)
            self.assertTrue(complete["complete"])


if __name__ == "__main__":
    unittest.main()
