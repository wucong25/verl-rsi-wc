"""Compose-independent analyze -> search -> evaluate -> adopt loop.

Only ports are injected here. The controller owns budget and verdicts; target
adapters own execution and return observations. Same-account seals are not an
adversarial trust boundary. No automatic release or source rewriting.
"""
from dataclasses import asdict
import copy
import math
import time

from rsi.core.identity import fingerprint
from rsi.core.contracts import CONFIRM, GAIN_AUDIT, MEMORY_PROBE, Decision
from rsi.config.run import validate
from rsi.analyze.brief import render as brief
from rsi.agent.proposal import harvest
from rsi.record.store import RunStore
from rsi.record.view import render
from rsi.record.integrity import source_digest
from rsi.sandbox.locks import exclusive


VERSION = "layered-controller-v1"


def charge(result):
    elapsed = result.get("elapsed_seconds")
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Missing valid execution cost; reconcile before resuming")
    return elapsed


def run(spec, target, strategy_factory, evaluator, goal, history=()):
    validate(spec)
    store = RunStore(spec.output)
    with exclusive(spec.output / "controller.lock"):
        try:
            return _locked(spec, target, strategy_factory, evaluator, goal, list(history), store)
        except Exception as error:
            # Keep raw observations untouched, including incomplete executions.
            store.put("controller-error.json", {"type": type(error).__name__, "error": str(error),
                                                 "status": "UNVERIFIED", "released": False})
            ledger = (store.load("ledger.json") if (spec.output / "ledger.json").exists()
                      else {"schema": 1, "task_id": spec.identity, "turns": [], "seconds": 0})
            ledger.update(stop="UNVERIFIED", integrity=False, released=False, error=str(error))
            store.put("ledger.json", ledger)
            store.put("complete.json", {"complete": False, "stop": "UNVERIFIED", "released": False,
                                        "note": "An interrupted execution may have additional unaccounted cost"})
            (spec.output / "report.md").write_text(
                "# RSI run report\n\nUNVERIFIED: " + str(error)
                + "\n\nInspect raw records and reconcile interrupted execution before resume.\n",
                encoding="utf-8")
            raise


def _locked(spec, target, strategy_factory, evaluator, goal, history, store):
    target.prepare(spec.context)
    seal = {"target": target.snapshot(), "rsi": source_digest()}
    protocol = {"version": VERSION, "context": spec.context, "task_id": spec.identity,
                "seed": spec.seed, "budget": asdict(spec.budget), "min_gain": spec.min_gain,
                "seal": seal, "base": target.base, "space": target.space, "history": history}
    if spec.stop_above_rate is not None:
        protocol["stop_above_rate"] = spec.stop_above_rate
    if spec.boundary:
        protocol["boundary"] = True
    protocol["require_reward"] = spec.require_reward
    protocol["evolve_neighbors"] = spec.evolve_neighbors
    if spec.max_peak_gib is not None:
        protocol["max_peak_gib"] = spec.max_peak_gib
    if spec.gain_audit:
        protocol["gain_audit"] = True
    if spec.random_control:
        protocol["random_control"] = True
    if spec.evolution:
        protocol["evolution"] = asdict(spec.evolution)
    store.freeze("protocol.json", protocol)

    def intact():
        return target.snapshot() == seal["target"] and source_digest() == seal["rsi"]

    def measure(directory, config, timeout):
        intent = f"intents/{directory.name}.json"
        if directory.exists() or (spec.output / intent).exists():
            raise RuntimeError("Interrupted execution requires process/cost reconciliation; refusing duplicate run")
        if not intact():
            raise RuntimeError("Frozen source or target changed")
        # A durable intent exists BEFORE starting any execution. A crash can
        # never silently cause a duplicate expensive baseline or trial.
        store.freeze(intent,
                     {"config": config, "timeout": timeout, "seal": seal})
        start = time.monotonic()
        result = target.execute(directory, copy.deepcopy(config), timeout)
        # Adapters can account additional cleanup. Never undercharge observed
        # wall time, including failed launches and validation.
        result = dict(result)
        result["elapsed_seconds"] = max(charge(result), time.monotonic() - start)
        if not intact():
            store.put("integrity-failure.json", {"directory": directory.name, "status": "UNVERIFIED"})
            raise RuntimeError("Frozen source or target changed during execution")
        return result

    if (spec.output / "reference.json").exists():
        baseline = store.load("reference.json")
        store.freeze("baseline-receipt.json", {"sha256": fingerprint(baseline)})
    else:
        baseline = measure(spec.output / "baseline", target.base, min(spec.budget.timeout, spec.budget.total_seconds))
        store.freeze("reference.json", baseline)
        store.freeze("baseline-receipt.json", {"sha256": fingerprint(baseline)})
    if not evaluator.evaluate(baseline, baseline).passed:
        raise RuntimeError("Baseline failed required measurement checks")
    strategy = strategy_factory(history)
    spent = charge(baseline)
    parent, parent_config = baseline, target.base
    ledger = {"schema": 1, "task_id": spec.identity, "turns": [], "seconds": spent,
              "stop": "attempt_budget", "released": False}
    if spec.evolution:
        ledger["evolution"] = strategy.progress(baseline)
    minimum = getattr(target, "minimum_seconds", 120)
    for iteration in range(1, spec.budget.trials + 1):
        if not intact():
            raise RuntimeError("Frozen source or target changed")
        directory = spec.output / f"trial-{iteration:03d}"
        existing = (directory / "observation.json").exists()
        # Replay completed turns before honoring a new stop or remaining budget.
        if not existing:
            if (spec.output / "stop.request.json").exists():
                ledger["stop"] = "user_stop"
                break
            if spec.budget.total_seconds - spent < minimum:
                ledger["stop"] = "time_budget"
                break
        config, audit = strategy.propose(baseline)
        if config is None:
            ledger["stop"] = audit["route"]
            store.put("stop.json", audit)
            break
        if (audit["route"] == "boundary_measurement") != spec.boundary:
            raise ValueError("Proposal and measurement budget differ")
        if (audit["route"] == "gain_audit") != spec.gain_audit:
            raise ValueError("Proposal and gain audit budget differ")
        route = audit["route"]
        diagnostic = route in (MEMORY_PROBE, GAIN_AUDIT)
        if (diagnostic or route == CONFIRM) and not spec.evolution:
            raise ValueError("Auto evolution action requires an enabled protocol")
        if diagnostic:
            limit = spec.evolution.memory_probes if route == MEMORY_PROBE else spec.evolution.gain_audits
            if sum(turn.get("route") == route for turn in ledger["turns"]) >= limit:
                raise ValueError("Exceeded the authorized diagnostic attempt budget")
        config, forecast, proposal_digest = harvest(config, audit)
        proposal_name = f"proposal-{iteration:03d}.json"
        store.freeze(proposal_name, audit)
        (spec.output / "TASK.md").write_text(brief(spec.identity, parent, audit,
                                                    max(0, spec.budget.total_seconds-spent)), encoding="utf-8")
        if existing:
            row = store.load(f"{directory.name}/observation.json")
            if (row["config"] != config or row["task_id"] != spec.identity
                    or row["proposal_sha"] != proposal_digest or row["forecast"] != forecast):
                raise ValueError("Resume forecast or observation identity mismatch")
        else:
            result = measure(directory, config, min(spec.budget.timeout, spec.budget.total_seconds-spent))
            if spec.evolution:
                result["evolution_mode"] = route
            if spec.boundary or route == MEMORY_PROBE:
                result.update(measurement_only=True, boundary_probe=True)
            if spec.gain_audit or route == GAIN_AUDIT:
                result["gain_audit"] = True
            if audit.get("gain_fallback"):
                result["gain_fallback"] = True
            row = {"task_id": spec.identity, "config": config, "result": result,
                   "forecast": forecast, "proposal_sha": proposal_digest}
            store.freeze(f"{directory.name}/observation.json", row)
        spent += charge(row["result"])
        evaluation = evaluator.evaluate(row["result"], baseline)
        if spec.evolution and row["result"].get("evolution_mode") != route:
            raise ValueError("Observation does not match the evolution action")
        if spec.boundary or route == MEMORY_PROBE:
            if not row["result"].get("measurement_only") or not row["result"].get("boundary_probe"):
                raise ValueError("Invalid probe receipt")
            decision = Decision(False, "boundary_measurement_only")
        elif spec.gain_audit or route == GAIN_AUDIT:
            if not row["result"].get("gain_audit"):
                raise ValueError("Invalid gain audit receipt")
            decision = Decision(False, "gain_audit_only")
        else:
            decision = goal.decide(evaluation, row["result"], parent)
        if decision.release:
            raise ValueError("This controller has no holdout release capability")
        store.turn(iteration, row, asdict(evaluation), asdict(decision))
        if decision.adopt:
            parent, parent_config = row["result"], config
        strategy.observe(config, row["result"], forecast)
        ledger["turns"].append({"turn": iteration, "status": row["result"]["status"],
                                 "throughput": row["result"].get("throughput"), "decision": asdict(decision)})
        if spec.evolution:
            ledger["turns"][-1]["route"] = route
            ledger["evolution"] = strategy.progress(baseline)
            if ledger["evolution"]["confirmed"]:
                ledger["stop"] = "evolution_goal_confirmed"
        ledger["seconds"] = spent
        store.put("history.json", {"task_id": spec.identity, "records": strategy.observed})
        store.put("ledger.json", ledger)
        progress = {"attempts": iteration, "seconds_including_failures": spent,
                    "adopted_throughput": parent["throughput"]}
        if spec.evolution:
            progress["evolution"] = ledger["evolution"]
        store.put("progress.json", progress)
        if ledger["stop"] == "evolution_goal_confirmed":
            break
        if spec.boundary and (not evaluation.passed or row["result"]["hbm_gib"] >
                              spec.context["hardware"]["capacity_gib"] - spec.context["runtime"]["safety_margin_gib"]):
            ledger["stop"] = "boundary_failed_or_over_limit"
            break
        if spec.gain_audit and (row["result"]["status"] == "oom" or
                (row["result"]["status"] == "ok" and row["result"]["hbm_gib"] > spec.max_peak_gib)):
            ledger["stop"] = "gain_audit_memory_failure"
            break
        if (spec.stop_above_rate is not None and evaluation.passed
                and row["result"]["throughput"] > spec.stop_above_rate):
            ledger["stop"] = "qualified_rate_exceeded"
            break
    integrity = intact()
    ledger["integrity"] = integrity
    ledger["incumbent_config"] = parent_config
    ledger["incumbent_throughput"] = parent["throughput"]
    store.put("ledger.json", ledger)
    store.put("complete.json", {"complete": integrity and (len(ledger["turns"]) == spec.budget.trials
                                                           or ledger["stop"] == "evolution_goal_confirmed"),
                                "stop": ledger["stop"], "attempts": len(ledger["turns"]),
                                "seconds": spent, "integrity": integrity, "released": False,
                                "note": "Single adaptive campaign, not a random-search comparison"})
    (spec.output / "report.md").write_text(render(ledger), encoding="utf-8")
    return ledger
