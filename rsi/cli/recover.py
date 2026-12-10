"""Explicit, separately sealed recovery branches. Preparing never runs training."""
import argparse
import copy
import json
import math
from pathlib import Path
import time

from rsi.core.identity import fingerprint
from rsi.core.metrics import eligible
from rsi.record.integrity import source_digest
from rsi.record.io import write
from rsi.sandbox.locks import exclusive, device_lease
from rsi.analyze.inputs import task_id
from rsi.analyze.physics import predict
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.plugins.targets.verl import qwen35 as adapter


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parent_data(parent):
    protocol, complete = load(parent / "protocol.json"), load(parent / "complete.json")
    if not complete.get("integrity") or complete.get("stop") != "needs_memory_measurement_or_smaller_candidates":
        raise ValueError("Recovery requires an intact stopped parent campaign")
    paths = sorted(parent.glob("trial-*/observation.json"))
    if len(paths) != complete["attempts"] or len(list((parent / "intents").glob("*.json"))) != len(paths)+1:
        raise ValueError("Unreconciled parent execution")
    rows = [load(p) for p in paths]
    baseline = load(parent / "reference.json")
    spent = baseline["elapsed_seconds"] + sum(r["result"]["elapsed_seconds"] for r in rows)
    if abs(spent-complete["seconds"]) > .01:
        raise ValueError("Parent cost mismatch")
    return protocol, complete, baseline, rows


def prepare(parent, output, mode, trials, seconds):
    parent, output = parent.resolve(), output.resolve()
    protocol, complete, baseline, rows = parent_data(parent)
    remaining = protocol["budget"]["total_seconds"]-complete["seconds"]
    attempts = protocol["budget"]["trials"]-complete["attempts"]
    if not 0 < trials <= attempts or not 120 <= seconds <= remaining:
        raise ValueError("Branch budget exceeds remaining parent authorization")
    if output.exists() or output == parent or parent in output.parents:
        raise ValueError("Use a new sibling output directory")
    context = protocol["context"]
    cap = context["hardware"]["capacity_gib"]
    threshold = cap-context["runtime"]["safety_margin_gib"]
    records = [{"task_id": protocol["task_id"], "config": protocol["base"], "result": baseline}]
    records += protocol["history"] + rows
    if mode == "measure_known_safe":
        # A remeasurement, never an unsafe unseen probe; ignore predicted speed.
        safe = [r for r in records if eligible(r["result"], baseline, cap)
                and r["result"]["hbm_gib"] <= threshold]
        if not safe:
            raise ValueError("No measured anchor below the unchanged safety threshold")
        config = min(safe, key=lambda r: r["result"]["hbm_gib"])["config"]
        configs = [copy.deepcopy(config)]
    elif mode == "smaller_space":
        model = EvolvingFeedbackModel(context, records)
        old_raw = predict(context, protocol["base"])
        configs = []
        seen = {fingerprint(r["config"]) for r in records}
        for kv in (.3, .2):
            config = dict(protocol["base"], **{adapter.ACTOR+"param_offload": True,
                                              adapter.ROLLOUT+"gpu_memory_utilization": kv})
            estimate = model.prediction(config)
            if (fingerprint(config) not in seen and estimate["raw"]["peak_gib"] < old_raw["peak_gib"]
                    and estimate["upper_peak_gib"] <= threshold
                    and estimate["raw"]["derived"]["rollout_concurrency_per_replica"] >= 1):
                configs.append(config)
        if not configs:
            raise ValueError("Smaller candidates still fail memory bounds; prepare measure_known_safe instead")
    else:
        raise ValueError("Unknown recovery mode")
    plan = {"schema": "recovery-branch-v1", "parent": str(parent),
            "parent_protocol_sha": fingerprint(protocol), "parent_complete_sha": fingerprint(complete),
            "context": context, "task_id": task_id(context), "mode": mode,
            "configs": configs[:trials], "budget": {"trials": min(trials, len(configs)), "seconds": seconds},
            "threshold_gib": threshold, "measurement_only": True, "released": False,
            "source": source_digest(), "note": "Separate instrumented branch; no throughput adoption or automatic continuation"}
    output.mkdir(parents=True, exist_ok=False)
    write(output / "branch-protocol.json", plan)
    write(output / "branch-protocol-sha.json", {"sha256": fingerprint(plan)})
    return plan


def reserve(state, plan, parent_protocol, parent_complete, branch_id, index, seconds):
    """Pure fail-closed budget transaction; caller persists under a shared lock."""
    key = f"{branch_id}:{index}"
    entries = state.setdefault("reservations", {})
    if key in entries:
        raise ValueError("Existing execution reservation; reconcile before retry")
    if len(entries) >= parent_protocol["budget"]["trials"]-parent_complete["attempts"]:
        raise ValueError("Shared attempt budget exhausted")
    spent = sum(e["charged_seconds"] for e in entries.values())
    branch_spent = sum(e["charged_seconds"] for e in entries.values() if e["branch_id"] == branch_id)
    if sum(e["branch_id"] == branch_id for e in entries.values()) >= plan["budget"].get("trials", 1):
        raise ValueError("Branch attempt budget exhausted")
    if not math.isfinite(seconds) or seconds <= 0 or spent+seconds > parent_protocol["budget"]["total_seconds"]-parent_complete["seconds"]:
        raise ValueError("Shared time budget exhausted")
    if branch_spent+seconds > plan["budget"]["seconds"]:
        raise ValueError("Branch time budget exhausted")
    entries[key] = {"branch_id": branch_id, "charged_seconds": seconds, "state": "reserved"}
    return key


def run(output, stage):
    from rsi.cli.physics import LAUNCH_FIELDS, validate_composed, verify_stage_context, enrich
    output, stage = output.resolve(), stage.resolve()
    plan = load(output / "branch-protocol.json")
    if fingerprint(plan) != load(output / "branch-protocol-sha.json")["sha256"]:
        raise ValueError("Prepared protocol changed")
    parent = Path(plan["parent"])
    protocol, complete, baseline, parent_rows = parent_data(parent)
    if fingerprint(protocol) != plan["parent_protocol_sha"] or fingerprint(complete) != plan["parent_complete_sha"]:
        raise ValueError("Parent changed")
    if source_digest() != plan["source"] or not output.is_relative_to(stage) or parent.parent != stage:
        raise ValueError("Source or stage mismatch; prepare a new branch")
    verify_stage_context(stage, plan["context"])
    snapshot = adapter.code_snapshot(stage)
    if snapshot != protocol["seal"]["target"]["code"]:
        raise ValueError("Training code changed")
    import hashlib
    if hashlib.sha256((stage / "run-arm.sh").read_bytes()).hexdigest() != protocol["seal"]["target"]["launcher"]:
        raise ValueError("Launcher changed")
    # All branches from this parent share reservations, outside its sealed records.
    registry = stage / ".recovery-budgets"
    registry.mkdir(exist_ok=True)
    identity = fingerprint({"parent": str(parent), "protocol": plan["parent_protocol_sha"]})
    budget_path = registry / (identity + ".json")
    with exclusive(output / "branch.lock"), exclusive(registry / (identity + ".lock")):
        state = load(budget_path) if budget_path.exists() else {"reservations": {}}
        results, spent = [], 0.
        for i, config in enumerate(plan["configs"], 1):
            timeout = min(protocol["budget"]["timeout"], plan["budget"]["seconds"]-spent)
            if timeout < 120:
                break
            directory = output / f"measurement-{i:03d}"
            if directory.exists():
                raise ValueError("Existing measurement; refusing duplicate execution")
            key = reserve(state, plan, protocol, complete, fingerprint(plan), i, timeout)
            write(budget_path, state)  # Durable reservation before accelerator work.
            started = time.monotonic()
            with device_lease("ascend", range(16)):
                result = adapter.execute(stage, str(directory.relative_to(stage)), config, timeout, snapshot,
                    allowed_fields=LAUNCH_FIELDS, telemetry=True,
                    configuration_validator=lambda resolved: validate_composed(plan["context"], config, resolved))
            result = enrich(result, directory)
            result["measurement_only"] = True
            result["elapsed_seconds"] = max(result["elapsed_seconds"], time.monotonic()-started)
            row = {"task_id": plan["task_id"], "config": config, "result": result,
                   "branch_protocol_sha": fingerprint(plan)}
            write(directory / "observation.json", row)
            state["reservations"][key].update(charged_seconds=result["elapsed_seconds"], state="finished")
            write(budget_path, state)
            spent += result["elapsed_seconds"]
            results.append(row)
            if source_digest() != plan["source"]:
                raise ValueError("Source changed during measurement")
            if hashlib.sha256((stage / "run-arm.sh").read_bytes()).hexdigest() != protocol["seal"]["target"]["launcher"]:
                raise ValueError("Launcher changed during measurement")
        write(output / "measurement-history.json", {"task_id": plan["task_id"], "records": results})
        write(output / "recovery-history.json", {"task_id": plan["task_id"],
              "records": protocol["history"] + parent_rows + results,
              "branch_protocol_sha": fingerprint(plan), "measurement_timings_excluded": True})
        write(output / "branch-complete.json", {"attempts": len(results), "seconds": spent,
              "measurement_only": True, "released": False, "full_stage_coverage": all(
                  not r["result"].get("missing_stages", ["unknown"]) for r in results) if results else False})
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--parent", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=("measure_known_safe", "smaller_space"), required=True)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--seconds", type=float, required=True)
    r = sub.add_parser("run")
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--stage", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "prepare":
        plan = prepare(args.parent, args.output, args.mode, args.trials, args.seconds)
        print(json.dumps({"prepared": True, "training_launched": False, "budget": plan["budget"]}))
    else:
        run(args.output, args.stage)


if __name__ == "__main__":
    main()
