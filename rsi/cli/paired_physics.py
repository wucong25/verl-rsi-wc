"""Repeat alternating measurements against a shared frozen reference."""
from itertools import combinations
import math
import random
import statistics
import time

from rsi.analyze.inputs import apply_candidate, load_document, task_id
from rsi.controller.loop import charge
from rsi.core.identity import fingerprint, key
from rsi.evaluate.checks import performance_checks
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.knowledge.history import read_history
from rsi.record.integrity import source_digest
from rsi.record.store import RunStore
from rsi.sandbox.locks import exclusive


def prompt_receipt(result):
    rows = {step: {e["sha256"] for e in result.get("prompt_batches", []) if e["step"] == step}
            for step in (2, 3)}
    if all(len(hashes) == 1 for hashes in rows.values()):
        return [next(iter(hashes)) for hashes in rows.values()]
    return None


def report(protocol, pairs):
    threshold = protocol["peak_limit"]
    evaluator = performance_checks(threshold, require_reward=protocol["require_reward"])
    rates = {item["id"]: [] for item in protocol["candidates"]}
    deltas = {key_: [] for key_ in rates}
    curves = {"reference": [], "candidate": []}
    completed, receipt_mismatch, directions = 0, 0, []
    cohort_receipt = None
    elapsed = {"reference": 0., "candidate": 0.}
    for pair in pairs:
        results = pair["results"]
        for side, result in results.items():
            elapsed[side] += charge(result)
        if len(results) != 2:
            continue
        completed += 1
        reference, candidate = results["reference"], results["candidate"]
        if reference.get("status") != "ok" or candidate.get("status") != "ok":
            continue
        receipt = prompt_receipt(reference)
        if not receipt or receipt != prompt_receipt(candidate) or (cohort_receipt and receipt != cohort_receipt):
            receipt_mismatch += 1
            continue
        cohort_receipt = receipt
        if not evaluator.evaluate(reference, reference).passed or not evaluator.evaluate(candidate, reference).passed:
            continue
        delta = candidate["throughput"]/reference["throughput"]-1
        candidate_id = pair["id"]
        rates[candidate_id].append(candidate["throughput"])
        deltas[candidate_id].append(delta)
        # A pair is usable only after both measurements and receipt checks finish.
        pair_elapsed = sum(elapsed.values())
        curves["reference"].append([pair_elapsed, reference["throughput"]])
        curves["candidate"].append([pair_elapsed, candidate["throughput"], candidate_id])

    summaries = []
    for item in protocol["candidates"]:
        values = deltas[item["id"]]
        median = statistics.median(values) if values else None
        if len(values) >= 2 and abs(median) > protocol["tie_band"]:
            directions.append(item["predicted_gain"] * median > 0)
        summaries.append({**item, "valid_pairs": len(values), "paired_gains": values,
                          "median_gain": median,
                          "median_throughput": statistics.median(rates[item["id"]]) if values else None})
    ordering = []
    for a, b in combinations((s for s in summaries if s["valid_pairs"] >= 2), 2):
        diff = a["median_gain"] - b["median_gain"]
        if abs(diff) > protocol["tie_band"]:
            ordering.append(diff * (a["predicted_gain"] - b["predicted_gain"]) > 0)
    return {"protocol": protocol, "pairs": pairs, "completed_pairs": completed,
            "receipt_mismatch_or_missing": receipt_mismatch, "cohort_receipt": cohort_receipt, "candidates": summaries,
            "direction_accuracy": sum(directions)/len(directions) if directions else None,
            "direction_comparisons": len(directions),
            "ranking_accuracy": sum(ordering)/len(ordering) if ordering else None,
            "ranking_comparisons": len(ordering), "curves": curves, "seconds": sum(elapsed.values())}


def check_comparison(a, b):
    keys = ("task_id", "reference", "require_reward", "tie_band", "repeats", "seed", "timeout",
            "peak_limit", "telemetry", "seal", "model_revision")
    if (any(a[k] != b[k] for k in keys)
            or a["order"] == b["order"]
            or {key(c["config"]) for c in a["candidates"]} != {key(c["config"]) for c in b["candidates"]}):
        raise ValueError("Equal-time comparison requires matched predicted and random protocols")


def equal_time(left, right):
    check_comparison(left["protocol"], right["protocol"])
    if not left["cohort_receipt"] or left["cohort_receipt"] != right["cohort_receipt"]:
        raise ValueError("Equal-time arms require a shared verified prompt receipt")
    horizon = min(left["seconds"], right["seconds"])
    best, repeated = {}, {}
    for arm in (left, right):
        order = arm["protocol"]["order"]
        groups = {}
        for elapsed, rate, candidate_id in arm["curves"]["candidate"]:
            if elapsed <= horizon:
                groups.setdefault(candidate_id, []).append(rate)
        best[order] = max((rate for rates in groups.values() for rate in rates), default=None)
        repeated[order] = max((statistics.median(rates) for rates in groups.values() if len(rates) >= 2), default=None)
    return {"seconds": horizon, "best_throughput": best, "best_repeated_median_throughput": repeated}


def run(args, target, context, frozen_baseline, reference, candidates):
    output = args.output.resolve()
    if not output.is_relative_to(target.stage) or output == target.stage:
        raise ValueError("Output must be a new run directory inside the frozen stage")
    if (args.repeats < 2 or not all(math.isfinite(x) for x in (args.timeout, args.total_seconds, args.tie_band))
            or args.total_seconds < args.timeout or args.timeout < target.minimum_seconds
            or args.tie_band < 0):
        raise ValueError("Specify at least two repeats, a valid tie band and execution budget")
    identity = task_id(context)
    history = read_history(args.history, identity)
    model = EvolvingFeedbackModel(context, [{"task_id": identity, "config": target.base,
                                             "result": frozen_baseline}] + history)
    profile = apply_candidate(context["script"], reference)
    limit = context["hardware"]["capacity_gib"]-context["runtime"]["safety_margin_gib"]
    reference_forecast = model.prediction(reference)
    planned, seen = [], set()
    for config in candidates:
        candidate = apply_candidate(context["script"], config)
        changed = {k for k in profile.keys() | candidate.keys() if profile.get(k) != candidate.get(k)}
        if len(changed) != 1 and changed != {"recompute_method", "recompute_layers"}:
            raise ValueError("Each candidate must change one setting from the reference")
        candidate_id = fingerprint(candidate)
        if candidate_id in seen:
            raise ValueError("Duplicate paired candidate")
        seen.add(candidate_id)
        forecast = model.prediction(config)
        if max(forecast["upper_peak_gib"], reference_forecast["upper_peak_gib"]) > limit:
            raise ValueError("Paired configurations must pass the memory upper bound")
        planned.append({"id": candidate_id, "config": config, "changed": sorted(changed),
                        "predicted_gain": reference_forecast["step_seconds"]/forecast["step_seconds"]-1,
                        "forecast": forecast})
    if len(planned) < 2:
        raise ValueError("Supply at least two distinct fast candidates for ranking")
    planned.sort(key=lambda c: c["id"])
    rng = random.Random(args.seed)
    if args.order == "predicted":
        planned.sort(key=lambda c: c["predicted_gain"], reverse=True)
    else:
        rng.shuffle(planned)

    store = RunStore(output)
    with exclusive(output / "controller.lock"):
        target.prepare(context)
        seal = {"target": target.snapshot(), "source": source_digest()}
        protocol = {"task_id": identity, "reference": reference, "candidates": planned,
                    "order": args.order, "seed": args.seed, "repeats": args.repeats,
                    "timeout": args.timeout, "total_seconds": args.total_seconds, "peak_limit": limit,
                    "tie_band": args.tie_band, "require_reward": not args.ignore_reward,
                    "telemetry": "paired", "seal": seal, "reference_forecast": reference_forecast,
                    "model_revision": model.revision}
        comparison = load_document(args.compare) if args.compare else None
        if comparison is not None:
            check_comparison(protocol, comparison["protocol"])
            if not comparison["cohort_receipt"]:
                raise ValueError("Comparison report has no verified prompt pair")
            protocol["comparison_sha"] = fingerprint(comparison)
        store.freeze("paired-protocol.json", protocol)
        pairs, spent = [], 0.
        # Interleave candidates per repeat, with a balanced order within each pair.
        for repeat in range(args.repeats):
            for index, item in enumerate(planned):
                pair = {"id": item["id"], "repeat": repeat, "results": {}}
                pairs.append(pair)
                sides = ("reference", "candidate") if (repeat + index) % 2 == 0 else ("candidate", "reference")
                for side in sides:
                    name = f"pair-{repeat+1:02d}-{index+1:02d}-{side}"
                    receipt = f"{name}/observation.json"
                    intent = f"intents/{name}.json"
                    config = reference if side == "reference" else item["config"]
                    if (output / receipt).exists():
                        row = store.load(receipt)
                        if row["config"] != config or row["seal"] != seal:
                            raise ValueError("Paired observation identity mismatch")
                        result = row["result"]
                    else:
                        if (output / intent).exists() or (output / name).exists():
                            raise RuntimeError("Interrupted measurement requires cost reconciliation")
                        remaining = args.total_seconds - spent
                        if remaining < target.minimum_seconds or (output / "stop.request.json").exists():
                            reason = "time_budget" if remaining < target.minimum_seconds else "user_stop"
                            return finish(store, protocol, pairs, comparison, reason)
                        store.freeze(intent, {"config": config, "seal": seal})
                        start = time.monotonic()
                        result = target.execute(output / name, config, min(args.timeout, remaining))
                        result["elapsed_seconds"] = max(charge(result), time.monotonic() - start)
                        if target.snapshot() != seal["target"] or source_digest() != seal["source"]:
                            raise RuntimeError("Paired source changed during execution")
                        store.freeze(receipt, {"config": config, "seal": seal, "result": result})
                    pair["results"][side] = result
                    spent += charge(result)
                progress = finish(store, protocol, pairs, None, "running")
                if (all(r["status"] == "ok" for r in pair["results"].values())
                        and progress["receipt_mismatch_or_missing"]):
                    return finish(store, protocol, pairs, comparison, "prompt_receipt_failed")
        return finish(store, protocol, pairs, comparison, "completed")


def finish(store, protocol, pairs, compare, stop):
    summary = report(protocol, pairs)
    summary["stop"] = stop
    store.put("paired-report.json", summary)
    # Import the repeated measured configurations using the same task identity.
    cases = {item["id"]: item["config"] for item in protocol["candidates"]}
    records = []
    check = performance_checks(protocol["peak_limit"], require_reward=False)
    for pair in pairs:
        results = pair["results"]
        reference, candidate = results.get("reference", {}), results.get("candidate", {})
        receipt = prompt_receipt(reference)
        matched = receipt and receipt == prompt_receipt(candidate) and receipt == summary["cohort_receipt"]
        for side, result in results.items():
            if result.get("status") == "oom" or (matched and check.evaluate(result, reference).passed):
                records.append({"task_id": protocol["task_id"],
                                "config": protocol["reference"] if side == "reference" else cases[pair["id"]],
                                "result": result})
    store.put("paired-history.json", {"task_id": protocol["task_id"], "records": records})
    if compare is not None:
        if not summary["cohort_receipt"]:
            summary["equal_time_pending"] = "No verified prompt pair in this run"
        else:
            summary["equal_time"] = equal_time(summary, compare)
        store.put("paired-report.json", summary)
    return summary
