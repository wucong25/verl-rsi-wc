import json
import math
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi import qwen35_search, search_report
from rsi.qwen35_search import ACTOR, BASE, ROLLOUT, TRANSFORMER, candidates
from rsi.search_policy_v2 import PolicyV2, boundaries, classify_oom, features, predict

TASK = {"algorithm": "grpo", "precision": "bf16", "backend": "mindspeed", "hardware": "910C"}
BASELINE = {"status": "ok", "throughput": 100, "tokens": 1000, "reward": .2,
            "hbm_gib": 50, "elapsed_seconds": 100, "gain": 0}


def record(config, **result):
    return {"task": TASK, "config": config, "result": result}


class SearchPolicyV2Test(unittest.TestCase):
    def test_trace_attribution_unknown_host_and_ambiguity(self):
        for stage, function in (("actor_update", "update_actor"), ("parameter_load", "load_weights"),
                                ("rollout", "generate_sequences")):
            result = classify_oom(f'File "worker.py", line 10, in {function}\nRuntimeError: NPU out of memory')
            self.assertEqual(result["oom_stage"], stage)
            self.assertEqual(result["oom_kind"], "device")
            self.assertTrue(result["oom_evidence"])
        self.assertEqual(classify_oom("host out of memory update_actor")["oom_kind"], "unknown")
        self.assertEqual(classify_oom("NPU out of memory")["oom_stage"], "unknown")
        self.assertEqual(classify_oom("in load_weights\nin update_actor\nNPU out of memory")["oom_stage"], "unknown")

    def test_actor_boundary_blocks_lower_recompute_not_other_tp_or_method(self):
        failed = BASE | {TRANSFORMER + "recompute_method": "block", TRANSFORMER + "recompute_num_layers": 12}
        evidence = [(record(failed, status="oom", oom_kind="device", oom_stage="actor_update"), 1)]
        danger = failed | {TRANSFORMER + "recompute_num_layers": 1}
        self.assertTrue(boundaries(danger, evidence)[0])
        self.assertFalse(boundaries(BASE, evidence)[0])
        self.assertFalse(boundaries(danger | {ROLLOUT + "tensor_model_parallel_size": 4}, evidence)[0])
        self.assertFalse(boundaries(failed | {TRANSFORMER + "recompute_num_layers": 24}, evidence)[0])

    def test_rollout_boundary_and_success_contradiction(self):
        failed = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        danger = BASE | {ACTOR + "param_offload": False}
        evidence = [(record(failed, status="oom", oom_kind="device", oom_stage="rollout"), 1)]
        self.assertTrue(boundaries(danger, evidence)[0])
        evidence.append((record(BASE, **BASELINE), 1))
        blocked, conflicts = boundaries(danger, evidence)
        self.assertFalse(blocked)
        self.assertTrue(conflicts)

    def test_unknown_stage_does_not_create_neighbor_boundary(self):
        other = BASE | {ACTOR + "param_offload": False}
        evidence = [(record(BASE, status="oom", oom_kind="device", oom_stage="unknown"), 1)]
        self.assertFalse(boundaries(other, evidence)[0])
        self.assertTrue(boundaries(BASE, evidence)[0])

    def test_interaction_regression_learns_joint_effect(self):
        rows = []
        for off in (True, False):
            for kv in (.4, .6):
                config = BASE | {ACTOR + "param_offload": off, ROLLOUT + "gpu_memory_utilization": kv}
                gain = .15 if (not off and kv == .4) else -.1
                rows.append((record(config, status="ok", gain=gain), 1))
        predicted = [predict(r["config"], rows, "gain")[0] for r, _ in rows]
        self.assertGreater(predicted[2], 0)
        self.assertTrue(all(v < 0 for i, v in enumerate(predicted) if i != 2))
        self.assertEqual(len(features(BASE)), 11)

    def test_cost_prediction_and_timeout_cost_not_oom(self):
        fast = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        slow = BASE | {ACTOR + "param_offload": False}
        history = [record(fast, **(BASELINE | {"gain": .1, "elapsed_seconds": 30})),
                   record(slow, **(BASELINE | {"gain": .1, "elapsed_seconds": 300}))]
        engine = PolicyV2("rsi-memory", [fast, slow], BASE, TASK, 1, history)
        with patch.object(engine.rng, "random", return_value=.9):
            chosen, ranking = engine.propose(BASELINE)
        self.assertEqual(chosen, fast)
        rows = {r["config"][ACTOR + "param_offload"]: r for r in ranking}
        self.assertLess(rows[True]["predicted_seconds"], rows[False]["predicted_seconds"])
        timeout = [record(slow, status="timeout", elapsed_seconds=500)]
        engine = PolicyV2("rsi-memory", [slow], BASE, TASK, 1, timeout)
        _, ranking = engine.propose(BASELINE)
        self.assertEqual(ranking[0]["risk"], 0)
        self.assertGreater(ranking[0]["predicted_seconds"], 100)

    def test_random_exploration_never_crosses_boundary(self):
        failed = BASE | {ACTOR + "param_offload": False}
        safe = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        history = [record(failed, status="oom", oom_kind="device", oom_stage="parameter_load")]
        engine = PolicyV2("rsi-memory", [failed, safe], BASE, TASK, 1, history)
        with patch.object(engine.rng, "random", return_value=0):
            chosen, ranking = engine.propose(BASELINE)
        self.assertEqual(chosen, safe)
        self.assertEqual(ranking[0]["selection_mode"], "epsilon_random_feasible")
        engine.observe(safe, BASELINE)
        chosen, ranking = engine.propose(BASELINE)
        self.assertIsNone(chosen)
        self.assertTrue(all(r["blocked"] for r in ranking))

    def test_cold_isolation_and_cross_hardware_never_hard_blocks(self):
        failed = BASE | {ACTOR + "param_offload": False}
        history = [record(failed, status="oom", oom_kind="device", oom_stage="parameter_load")]
        a = PolicyV2("rsi", [failed], BASE, TASK, 17, history)
        b = PolicyV2("rsi", [failed], BASE, TASK, 17)
        self.assertEqual(a.propose(BASELINE), b.propose(BASELINE))
        engine = PolicyV2("rsi-memory", [failed], BASE, TASK | {"hardware": "950"}, 17, history)
        self.assertEqual(engine.propose(BASELINE)[0], failed)

    def test_campaign_v2_resume_and_exhaustion_audit(self):
        failed = BASE | {ACTOR + "param_offload": False}
        safe = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        history = [record(failed, status="oom", oom_kind="device", oom_stage="parameter_load")]
        calls = []

        def measure(stage, arm, config, timeout, snapshot):
            calls.append(arm)
            return BASELINE

        with TemporaryDirectory() as temporary:
            stage = Path(temporary)
            experience = stage / "experience.json"
            experience.write_text(json.dumps({"task": TASK, "observations": history}))
            args = SimpleNamespace(stage=stage, output=stage / "campaign", experience=experience,
                                   trials=2, timeout=120, seed=17, policy_version="v2")
            with patch.object(qwen35_search, "exclusive", return_value=nullcontext()), \
                    patch.object(qwen35_search, "read_result", return_value=BASELINE), \
                    patch.object(qwen35_search, "code_snapshot", return_value={"source": "sha"}), \
                    patch.object(qwen35_search, "candidates", return_value=[failed, safe]), \
                    patch.object(qwen35_search, "execute", side_effect=measure), patch("builtins.print"):
                qwen35_search.campaign(args)
                count = len(calls)
                qwen35_search.campaign(args)
                self.assertEqual(count, len(calls))
                result = search_report.read_campaign(args.output)
                self.assertEqual(result["policies"]["rsi-memory"]["trials"], 1)
                terminal = args.output / "rsi-memory/exhausted.json"
                terminal.write_text('{}')
                with self.assertRaisesRegex(ValueError, "Unverified exhaustion"):
                    search_report.read_campaign(args.output)
                args.policy_version = "v1"
                with self.assertRaisesRegex(ValueError, "Resume protocol differs"):
                    qwen35_search.campaign(args)


if __name__ == "__main__":
    unittest.main()
