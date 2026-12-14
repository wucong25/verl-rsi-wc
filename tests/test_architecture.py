import ast
from dataclasses import replace
import importlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from rsi.adopt.performance import PerformanceGoal
from rsi.agent.proposal import harvest
from rsi.config.run import validate
from rsi.controller.loop import run
from rsi.core.contracts import Budget, RunSpec
from rsi.core.identity import fingerprint
from rsi.evaluate.checks import performance_checks
from rsi.plugins.targets.toy import ToyStrategy, ToyTarget
from rsi.record.io import write
from rsi.sandbox.locks import exclusive

ROOT = Path(__file__).resolve().parents[1]


def specification(path, budget=None):
    context = {"target": "synthetic-toy-v1"}
    return RunSpec(Path(path), context, fingerprint(context), 0, budget or Budget(4, 1, 10))


def execute(spec, target=None, strategy=ToyStrategy):
    return run(spec, target or ToyTarget(), strategy, performance_checks(2), PerformanceGoal(spec.min_gain))


class ControllerTest(unittest.TestCase):
    def test_strict_rate_stop_requires_quality_and_survives_resume(self):
        for rate, count in [(109, 1), (110, 4), (120, 4)]:
            with TemporaryDirectory() as temp:
                spec = replace(specification(temp), stop_above_rate=rate)
                ledger = execute(spec)
                self.assertEqual(len(ledger["turns"]), count)
                self.assertEqual(ledger["stop"], "qualified_rate_exceeded" if rate < 120 else "attempt_budget")
                self.assertEqual(execute(spec), ledger)
                with self.assertRaises(ValueError):
                    validate(replace(spec, stop_above_rate=float("nan")))


    def test_end_to_end_adoption_guards_failed_cost_and_idempotent_resume(self):
        with TemporaryDirectory() as temp:
            spec = specification(temp)
            target = ToyTarget()
            with patch.object(target, "execute", wraps=target.execute) as calls:
                ledger = execute(spec, target)
                restored = execute(spec, target)
            self.assertEqual(calls.call_count, 5)
            self.assertEqual(ledger, restored)
            self.assertGreaterEqual(ledger["seconds"], .05)
            self.assertEqual([r["decision"]["adopt"] for r in ledger["turns"]], [True, False, False, True])
            self.assertEqual(ledger["incumbent_throughput"], 120)
            self.assertFalse(ledger["released"])
            self.assertTrue((Path(temp)/"TASK.md").is_file())
            self.assertTrue((Path(temp)/"report.md").is_file())

    def test_interruption_intent_blocks_duplicate_execution(self):
        with TemporaryDirectory() as temp:
            spec = specification(temp)
            write(Path(temp)/"intents/baseline.json", {"unreconciled": True})
            with patch.object(ToyTarget, "execute") as called:
                with self.assertRaisesRegex(RuntimeError, "reconciliation"):
                    execute(spec)
            called.assert_not_called()
            self.assertIn("UNVERIFIED", (Path(temp)/"report.md").read_text())

    def test_stop_after_current_measurement_and_explicit_resume(self):
        with TemporaryDirectory() as temp:
            spec = specification(temp)
            target = ToyTarget()
            original = target.execute
            def measure(directory, config, timeout):
                result = original(directory, config, timeout)
                if config == {"variant": "fast"}:
                    write(Path(temp)/"stop.request.json", {"requested": True})
                return result
            with patch.object(target, "execute", side_effect=measure) as calls:
                ledger = execute(spec, target)
            self.assertEqual(calls.call_count, 2)
            self.assertEqual(ledger["stop"], "user_stop")
            self.assertEqual(len(ledger["turns"]), 1)
            (Path(temp)/"stop.request.json").unlink()
            self.assertEqual(len(execute(spec)["turns"]), 4)

    def test_failed_attempts_exhaust_time_budget(self):
        with TemporaryDirectory() as temp:
            target = ToyTarget()
            original = target.execute
            def measure(directory, config, timeout):
                return original(directory, config, timeout) | {"elapsed_seconds": 1}
            with patch.object(target, "execute", side_effect=measure) as calls:
                ledger = execute(specification(temp, Budget(4, 1, 3)), target)
            self.assertEqual(calls.call_count, 3)  # baseline + success + OOM
            self.assertEqual(ledger["seconds"], 3)
            self.assertEqual(ledger["stop"], "time_budget")

    def test_raw_evidence_tampering_is_not_silently_adopted_on_resume(self):
        with TemporaryDirectory() as temp:
            spec = specification(temp)
            execute(spec)
            path = Path(temp)/"trial-001/observation.json"
            row = json.loads(path.read_text())
            row["result"]["throughput"] = 999
            write(path, row)
            with self.assertRaisesRegex(ValueError, "Immutable record changed"):
                execute(spec)
            self.assertEqual(json.loads((Path(temp)/"ledger.json").read_text())["stop"], "UNVERIFIED")
            self.assertFalse(json.loads((Path(temp)/"complete.json").read_text())["complete"])

    def test_changed_budget_or_context_cannot_reuse_run(self):
        with TemporaryDirectory() as temp:
            spec = specification(temp)
            execute(spec)
            with self.assertRaisesRegex(ValueError, "Immutable record changed"):
                execute(replace(spec, budget=Budget(5, 1, 10)))

    def test_forecast_does_not_override_real_evaluation(self):
        with TemporaryDirectory() as temp:
            class Optimist(ToyStrategy):
                def propose(self, baseline):
                    config, audit = super().propose(baseline)
                    for row in audit["ranking"]:
                        row["prediction"] = {"throughput": 1e9, "passed": True, "adopt": True}
                    return config, audit
            ledger = execute(specification(temp), strategy=Optimist)
            self.assertFalse(ledger["turns"][2]["decision"]["adopt"])

    def test_source_change_after_execution_fails_closed(self):
        with TemporaryDirectory() as temp:
            target = ToyTarget()
            original = target.execute
            def mutate(directory, config, timeout):
                row = original(directory, config, timeout)
                target.snapshot = lambda: {"changed": True}
                return row
            with patch.object(target, "execute", side_effect=mutate):
                with self.assertRaisesRegex(RuntimeError, "changed during execution"):
                    execute(specification(temp), target)
            self.assertFalse((Path(temp)/"reference.json").exists())

    def test_proposal_harvest_detaches_and_rejects_mismatch(self):
        config, audit = ToyStrategy().propose({})
        candidate, forecast, _ = harvest(config, audit)
        config["variant"] = "mutated"
        self.assertEqual(candidate, {"variant": "fast"})
        with self.assertRaises(ValueError):
            harvest({"unknown": True}, audit)

    def test_invalid_budget_and_missing_metrics_fail_closed(self):
        with self.assertRaises(ValueError):
            validate(specification("unused", Budget(1, float("nan"), 2)))
        result = {"status": "ok", "throughput": 1, "tokens": 0, "hbm_gib": 1, "reward": .5}
        self.assertFalse(performance_checks(2).evaluate(result, result).passed)

    def test_adoption_compares_to_parent_not_only_original_baseline(self):
        checks = performance_checks(2)
        parent = {"status": "ok", "throughput": 110, "tokens": 100, "reward": .5, "hbm_gib": 1}
        candidate = parent | {"throughput": 111}
        self.assertFalse(PerformanceGoal(.03).decide(checks.evaluate(candidate, parent), candidate, parent).adopt)

    def test_os_lock_excludes_a_second_controller(self):
        with TemporaryDirectory() as temp:
            with exclusive(Path(temp)/"lock"):
                with self.assertRaises(OSError):
                    with exclusive(Path(temp)/"lock"):
                        pass


# Enforced package boundaries. Compatibility facades at rsi/*.py are excluded;
# implementation packages must never import them to bypass the dependency DAG.
ALLOWED = {
    "core": {"core"}, "config": {"config", "core"}, "record": {"record", "core"},
    "runtime": {"runtime", "core"}, "analyze": {"analyze", "core", "record"},
    "knowledge": {"knowledge", "analyze", "core"},
    "search": {"search", "analyze", "knowledge", "core", "record"},
    "evaluate": {"evaluate", "core"}, "adopt": {"adopt", "core"},
    "agent": {"agent", "core"}, "doctor": {"doctor", "core"},
    "sandbox": {"sandbox", "core", "record"},
    "controller": {"controller", "core", "config", "analyze", "agent", "record", "sandbox"},
}


def violations(source, layer):
    errors = []
    for node in ast.walk(ast.parse(source)):
        modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                   else [a.name for a in node.names] if isinstance(node, ast.Import) else [])
        if isinstance(node, ast.ImportFrom) and node.module == "rsi":
            modules = ["rsi." + alias.name for alias in node.names]
        for module in modules:
            if module.startswith("rsi."):
                dependency = module.split(".")[1]
                if layer in ALLOWED and dependency not in ALLOWED[layer]:
                    errors.append(module)
            if module == "subprocess" and layer != "sandbox":
                errors.append("subprocess outside sandbox")
            if layer in ALLOWED and layer != "runtime" and module.split(".")[0] in ("torch", "torch_npu", "verl", "vllm"):
                errors.append("training stack in trusted layer")
        if isinstance(node, ast.ImportFrom) and node.level > 1:
            errors.append("cross-layer relative import")
    return errors


class ImportContractsTest(unittest.TestCase):
    def test_layer_boundaries(self):
        errors = []
        for path in (ROOT/"rsi").rglob("*.py"):
            relative = path.relative_to(ROOT/"rsi")
            if len(relative.parts) > 1:
                errors += [(str(relative), e) for e in violations(path.read_text(encoding="utf-8"), relative.parts[0])]
        self.assertEqual(errors, [])

    def test_counterexamples_for_every_trusted_layer(self):
        for layer in ALLOWED:
            with self.subTest(layer=layer):
                self.assertTrue(violations("from rsi.plugins.targets.verl import launch", layer))
        self.assertTrue(violations("from ..plugins import registry", "core"))
        self.assertTrue(violations("from rsi import plugins", "core"))
        self.assertTrue(violations("import subprocess", "controller"))
        self.assertTrue(violations("import torch", "evaluate"))

    def test_compatibility_modules_share_implementation_identity(self):
        for old, new in (("physics_model", "analyze.physics"), ("physics_policy", "search.physics"),
                         ("physics_search", "cli.physics"), ("population", "plugins.workflows.population"),
                         ("hardware", "plugins.hardware.base")):
            self.assertIs(importlib.import_module("rsi."+old), importlib.import_module("rsi."+new))


if __name__ == "__main__":
    unittest.main()
