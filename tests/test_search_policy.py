from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rsi import qwen35_search
from rsi import search_report
from rsi.qwen35_search import BASE, ACTOR, ROLLOUT, TRANSFORMER, audit_config, candidates
from rsi.search_policy import Policy, compatibility, eligible, summarize


TASK = {"algorithm": "grpo", "precision": "bf16", "backend": "mindspeed", "hardware": "910C"}
BASELINE = {"status": "ok", "throughput": 100, "tokens": 1000, "reward": .2, "hbm_gib": 50}


def nested(flat):
    root = {}
    for path, value in flat.items():
        dest = root
        parts = path.split(".")
        for part in parts[:-1]:
            dest = dest.setdefault(part, {})
        dest[parts[-1]] = value
    return root


class SearchPolicyTest(unittest.TestCase):
    def test_batch_algorithm_and_alias_tampering_fail_closed(self):
        flat = BASE | {"data.train_batch_size": 32, "algorithm.adv_estimator": "grpo",
                       ROLLOUT + "standalone_gpu_memory_utilization": .6}
        config = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        trial = flat | config | {ROLLOUT + "standalone_gpu_memory_utilization": .4}
        audit_config(nested(flat), nested(trial), config)
        for field, value in (("data.train_batch_size", 64), ("algorithm.adv_estimator", "gae"),
                             (ROLLOUT + "standalone_gpu_memory_utilization", .8)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_config(nested(flat), nested(trial | {field: value}), config)

    def test_search_space_cannot_mutate_frozen_dimensions(self):
        self.assertEqual(len(candidates()), 23)
        self.assertTrue(all(set(c) == set(BASE) for c in candidates()))

    def test_rollout_phase_does_not_reward_actor_rollout_ref_prefix(self):
        actor = BASE | {ACTOR + "param_offload": False}
        rollout = BASE | {ROLLOUT + "gpu_memory_utilization": .4}
        engine = Policy("rsi", [actor, rollout], BASE, TASK, 17)
        chosen, ranking = engine.propose(BASELINE | {"phases": {"gen": 70, "update_actor": 30}})
        self.assertEqual(chosen, rollout)
        self.assertEqual(next(r for r in ranking if r["config"] == actor)["phase_bonus"], 0)
        self.assertEqual(next(r for r in ranking if r["config"] == rollout)["phase_bonus"], .002)

    def test_feedback_changes_ranking_and_oom_is_not_repeated(self):
        space = [{"x": x, "y": y} for x in (0, 1) for y in (0, 1)]
        engine = Policy("rsi", space, {"x": 0, "y": 0}, TASK, 1)
        chosen, _ = engine.propose(BASELINE)
        engine.observe(chosen, {"status": "oom", "gain": -.25})
        next_config, ranking = engine.propose(BASELINE)
        self.assertNotEqual(chosen, next_config)
        self.assertGreater(sum(chosen[k] != next_config[k] for k in chosen), 1)
        self.assertTrue(any(r["oom_penalty"] > 0 for r in ranking))

    def test_transfer_is_soft_and_semantics_must_match(self):
        weight, reason = compatibility(TASK, TASK | {"hardware": "950"})
        self.assertGreater(weight, 0)
        self.assertLess(weight, 1)
        self.assertIn("remeasurement", reason)
        self.assertEqual(compatibility(TASK, TASK | {"algorithm": "ppo"})[0], 0)

    def test_cold_policy_never_reads_warm_history(self):
        history = [{"task": TASK, "config": {"x": 1}, "result": {"status": "ok", "gain": .2}}]
        for mode in ("random", "fixed", "rsi"):
            a = Policy(mode, [{"x": 0}, {"x": 1}], {"x": 0}, TASK, 17, history)
            b = Policy(mode, [{"x": 0}, {"x": 1}], {"x": 0}, TASK, 17)
            self.assertEqual(a.propose(BASELINE), b.propose(BASELINE))

    def test_reward_work_and_missing_metrics_cannot_win(self):
        for change in ({"reward": .1}, {"tokens": 1200}, {"hbm_gib": 65},
                       {"throughput": float("nan")}, {"status": "timeout"}):
            self.assertFalse(eligible(BASELINE | change, BASELINE, 64))
        rows = [{"result": BASELINE | {"throughput": 200, "reward": .1, "elapsed_seconds": 10}},
                {"result": {"status": "oom", "elapsed_seconds": 8}}]
        summary = summarize(rows, BASELINE, 64, 16)
        self.assertEqual(summary["best_throughput"], 100)
        self.assertIsNone(summary["first_effective_trial"])
        self.assertEqual(summary["device_seconds"], 288)
        self.assertEqual(summary["oom_fraction"], .5)

    def test_warm_prior_still_requires_a_new_measurement(self):
        history = [{"task": TASK, "config": {"x": 1}, "result": {"status": "ok", "gain": .2}}]
        engine = Policy("rsi-memory", [{"x": 0}, {"x": 1}], {"x": 0}, TASK, 1, history)
        config, _ = engine.propose(BASELINE)
        self.assertEqual(config, {"x": 1})
        self.assertEqual(engine.observed, [])
        self.assertEqual(summarize([], BASELINE, 64, 16)["best_gain"], 0)

    def test_campaign_measures_each_policy_and_resume_does_not_rerun(self):
        calls = []

        def measure(stage, arm, config, timeout, snapshot):
            calls.append(arm)
            return BASELINE | {"elapsed_seconds": 10}

        with TemporaryDirectory() as temporary:
            stage = Path(temporary)
            experience = stage / "experience.json"
            experience.write_text(json.dumps({"task": TASK, "observations": []}))
            args = SimpleNamespace(stage=stage, output=stage / "campaign", experience=experience,
                                   trials=2, timeout=120, seed=17)
            with patch.object(qwen35_search, "exclusive", return_value=nullcontext()), \
                    patch.object(qwen35_search, "read_result", return_value=BASELINE), \
                    patch.object(qwen35_search, "code_snapshot", return_value={"source": "sha"}), \
                    patch.object(qwen35_search, "execute", side_effect=measure), patch("builtins.print"):
                qwen35_search.campaign(args)
                self.assertEqual(len(calls), 9)  # fresh baseline + 4 independent policies x 2
                qwen35_search.campaign(args)
                self.assertEqual(len(calls), 9)
                summary = json.loads((args.output / "summary.json").read_text())
                self.assertEqual({r["trials"] for r in summary.values()}, {2})
                self.assertEqual({r["device_seconds"] for r in summary.values()}, {320})
                result = search_report.read_campaign(args.output)
                report = search_report.aggregate([result])
                self.assertIsNone(report["comparisons"]["rsi_minus_random"]["paired_bootstrap_95pct"])
                self.assertIn("random", search_report.markdown(report))
                # A completion marker alone cannot certify a complete comparison.
                missing = args.output / "random/trial-002/observation.json"
                saved = missing.read_text()
                missing.unlink()
                with self.assertRaisesRegex(ValueError, "missing observations"):
                    search_report.read_campaign(args.output)
                missing.write_text(saved)
                duplicate = json.loads(saved)
                first = json.loads((args.output / "random/trial-001/observation.json").read_text())
                duplicate["config"] = first["config"]
                missing.write_text(json.dumps(duplicate))
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    search_report.read_campaign(args.output)
                missing.write_text(saved)
                with self.assertRaises(ValueError):
                    search_report.aggregate([result, result])
                with self.assertRaises(ValueError):
                    search_report.aggregate([result | {"complete": False}])
                with self.assertRaises(ValueError):
                    search_report.aggregate([result, result | {"seed": 2, "protocol_fingerprint": "changed"}])
                args.trials = 3
                with self.assertRaises(ValueError):
                    qwen35_search.campaign(args)
                args.extend_budget = True
                args.budget_reason = "test user-authorized extension"
                qwen35_search.campaign(args)
                self.assertEqual(len(calls), 13)  # only four NEW measurements; no repeated baseline
                self.assertTrue((args.output / "budget-amendments/2-to-3.json").exists())
                summary = json.loads((args.output / "summary.json").read_text())
                self.assertEqual({r["trials"] for r in summary.values()}, {3})
                self.assertEqual({r["device_seconds"] for r in summary.values()}, {480})
                args.seed = 18
                with self.assertRaises(ValueError):
                    qwen35_search.campaign(args)

    def test_infrastructure_errors_do_not_become_oom_memory(self):
        observations = [{"task": TASK, "config": {"x": 1},
                         "result": {"status": "timeout", "gain": -.25}}]
        engine = Policy("rsi-memory", [{"x": 0}, {"x": 1}], {"x": 0}, TASK, 1, observations)
        _, ranking = engine.propose(BASELINE)
        self.assertTrue(all(row["oom_penalty"] == 0 for row in ranking))
        self.assertTrue(all(not row["evidence"] for row in ranking))

    def test_immutable_source_missing_is_not_empty_valid_fingerprint(self):
        with TemporaryDirectory() as temporary, self.assertRaises(ValueError):
            qwen35_search.tree_digest(Path(temporary) / "missing")


if __name__ == "__main__":
    unittest.main()
