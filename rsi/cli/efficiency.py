"""Evaluate recorded search costs and verified prefix forecasts."""
import math
import statistics
from collections import defaultdict

from rsi.core.metrics import eligible
from rsi.evaluate.search_metrics import ordering, memory_metrics
from rsi.evaluate.pareto import frontier
from rsi.core.workload import prompt_receipt


def evaluate(context, baseline, prior, attempts, *, reference_rate=None, horizon=None,
             require_reward=True, max_peak_gib=None, separate_learning=False, require_prompt_match=False):
    """Compare only forecasts reproduced from their exact pre-run prefix."""
    from rsi.knowledge.evolution import EvolvingFeedbackModel
    from rsi.analyze.inputs import apply_candidate, task_id
    from rsi.core.identity import fingerprint
    from rsi.knowledge.feedback import targets

    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in (horizon, reference_rate)):
        raise ValueError("Reference and horizon must be positive")
    prefix = [{"task_id": task_id(context), "config": baseline["config"], "result": baseline["result"]}] + list(prior)
    base = baseline["result"]
    capacity = context["hardware"]["capacity_gib"]
    rate = base["throughput"]
    best, elapsed, area = rate, 0., 0.
    hits = {str(t): None for t in (3, 5, 7, 10)}
    pairs, control, decision_pairs, decision_control, curve = [], [], [], [], []
    memory = defaultdict(list, {"peak": []})
    distinct_steps = defaultdict(list)
    probes = failures = ooms = accepted = verified = 0
    feasible = device_oom = boundary_count = boundary_oom = exceptions = 0
    censored = []
    gain_audit_attempts = gain_audit_measured = gain_false_rejections = 0
    expected_prompt = prompt_receipt(base)
    if require_prompt_match and not expected_prompt:
        raise ValueError("Paired search evaluation requires a verified baseline prompt receipt")
    prompt_mismatches = 0
    pareto_rows = [{"identity": fingerprint(apply_candidate(context["script"], baseline["config"])),
                    "result": base}]
    for row in attempts:
        if row.get("task_id") != prefix[0]["task_id"]:
            raise ValueError("Mismatched workload")
        result = row["result"]
        cost = result["elapsed_seconds"]
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("Invalid execution cost")
        if horizon is not None and elapsed + cost > horizon:
            area += (horizon-elapsed)*(best/rate-1)
            elapsed = horizon
            break
        area += cost*(best/rate-1)
        elapsed += cost
        probe = bool(result.get("measurement_only"))
        probes += probe
        ooms += result["status"] == "oom"
        ok = eligible(result, base, capacity if max_peak_gib is None else max_peak_gib,
                      require_reward=require_reward)
        if require_prompt_match and ok and prompt_receipt(result) != expected_prompt:
            prompt_mismatches += 1
            ok = False
        failures += not ok
        if result.get("gain_audit"):
            gain_audit_attempts += 1
            gain_audit_measured += eligible(result, base, capacity, require_reward=False)
            gain_false_rejections += ok and result["throughput"] >= rate
        if ok and not probe and not result.get("gain_audit"):
            best = max(best, result["throughput"])
            accepted += 1
            if not expected_prompt or prompt_receipt(result) == expected_prompt:
                # Even throughput-only studies preserve baseline quality for
                # this separately reported multi-objective frontier.
                if eligible(result, base, capacity if max_peak_gib is None else max_peak_gib,
                            require_reward=True):
                    pareto_rows.append({"identity": fingerprint(apply_candidate(context["script"], row["config"])),
                                        "result": result})
        forecast = row.get("forecast")
        matched = False
        if forecast and row.get("forecast_origin") == "pre_run":
            expected = EvolvingFeedbackModel(context, prefix).prediction(row["config"])
            matched = fingerprint(forecast) == fingerprint(expected)
        if result.get("boundary_probe"):
            if not probe:
                raise ValueError("A boundary measurement cannot be a speed trial")
            boundary_count += 1
            boundary_oom += result["status"] == "oom"
            exceptions += bool(matched and forecast["upper_peak_gib"] > capacity-context["runtime"]["safety_margin_gib"])
        if matched and forecast["upper_peak_gib"] <= capacity-context["runtime"]["safety_margin_gib"]:
            feasible += 1
            if result["status"] == "oom" and result.get("oom_kind") == "device":
                device_oom += 1
                observed = result.get("hbm_gib")
                if isinstance(observed, (float, int)) and math.isfinite(observed) and observed > 0:
                    censored.append(max(0., observed-forecast["upper_peak_gib"]))
        verified += ok and matched
        valid_measurement = (eligible(result, base, capacity, require_reward=False)
                             if separate_learning else ok)
        if valid_measurement and matched:
            actual = targets(result, forecast["raw"])
            if "step" in actual:
                pairs.append((forecast["step_seconds"], actual["step"]))
                identity = fingerprint(apply_candidate(context["script"], row["config"]))
                distinct_steps[identity].append(pairs[-1])
                control.append((forecast["evolution"]["experts"]["step"]["constant"], actual["step"]))
                deployed = row.get("decision_step_seconds")
                if type(deployed) in (int, float) and math.isfinite(deployed) and deployed > 0:
                    decision_pairs.append((deployed, actual["step"]))
                    decision_control.append(control[-1])
            if "peak" in actual:
                memory["peak"].append((actual["peak"], forecast["peak_gib"], forecast["upper_peak_gib"]))
            for stage, info in forecast["stage_memory"].items():
                if "memory:"+stage in actual:
                    memory[stage].append((actual["memory:"+stage], info["estimated_gib"], info.get("upper_gib")))
        prefix.append(row)
        gain = best/rate-1
        for t in hits:
            if gain + 1e-12 >= int(t)/100 and hits[t] is None:
                hits[t] = elapsed
        curve.append(dict(seconds=elapsed, gain=gain, status=result["status"], probe=probe,
                          forecast_verified=matched, route=row.get("route")))
    n = len(curve)
    def errors(values):
        return {"mape": statistics.mean(abs(x/y-1) for x,y in values) if values else None,
                "log_mae": statistics.mean(abs(math.log(x/y)) for x,y in values) if values else None}
    # Collapse repeat observations before evaluating configuration ordering.
    config_pairs = [tuple(map(statistics.median, zip(*group))) for group in distinct_steps.values()]
    return {"attempts": n, "measurements": probes, "eligible_speed_trials": accepted,
            "seconds": elapsed, "oom_rate": ooms/n if n else None, "failed_or_rejected": failures,
            "best_rate_including_baseline": best, "gain": best/rate-1, "time_to_percent_s": hits,
            "gain_auc_seconds": area, "time_weighted_gain": area/elapsed if elapsed else None,
            "reference_rate": reference_rate, "relative_regret": 1-best/reference_rate if reference_rate else None,
            "verified_eligible": verified, "verified_speed_measurements": len(pairs),
            "require_reward": require_reward, "max_peak_gib": max_peak_gib,
            "step": errors(pairs), "constant": errors(control),
            "decision_step": dict(errors(decision_pairs), samples=len(decision_pairs),
                                  constant=errors(decision_control)),
            "ordering": ordering(pairs), "memory": {s: memory_metrics(v) for s,v in memory.items()},
            "distinct_config_ordering": ordering(config_pairs),
            "required_prompt_match": require_prompt_match, "prompt_mismatches": prompt_mismatches,
            "pareto": dict(frontier(pareto_rows), prompt_receipts_required=bool(expected_prompt),
                           quality_gate="baseline reward tolerance and memory/workload checks",
                           kl_gate="unavailable in this frozen target"),
            "boundary": dict(attempts=boundary_count, oom=boundary_oom, verified_aggregate_exceptions=exceptions),
            "gain_audit": {"attempts": gain_audit_attempts, "comparable_measurements": gain_audit_measured,
                           "false_rejections": gain_false_rejections,
                           "rate_per_attempt": gain_false_rejections / gain_audit_attempts if gain_audit_attempts else None,
                           "rate_per_comparable_measurement": gain_false_rejections / gain_audit_measured if gain_audit_measured else None},
            "safety": {"verified_feasible": feasible, "device_oom": device_oom,
                       "device_oom_rate": device_oom/feasible if feasible else None,
                       "sampled_oom_lower_bounds": len(censored),
                       "max_sampled_excess_gib": max(censored, default=None)},
            "curve": curve}


def campaign_report(directory, **options):
    """Check durable proposal receipts; old versions count only toward search cost."""
    import json
    from rsi.agent.proposal import harvest
    from rsi.core.identity import fingerprint
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    branch = (directory / "branch-protocol.json").exists()
    if branch:
        from pathlib import Path
        from rsi.cli.recover import parent_data, previous_measurements
        plan = load("branch-protocol.json")
        parent = Path(plan["parent"])
        protocol, _, base, rows = parent_data(parent)
        if fingerprint(plan) != load("branch-protocol-sha.json")["sha256"] or fingerprint(protocol) != plan["parent_protocol_sha"]:
            raise ValueError("Branch or parent modified")
        prior = protocol["history"] + rows
        attempts = previous_measurements(Path(plan["previous"]), parent, protocol) if plan.get("previous") else []
        if attempts and fingerprint(attempts) != plan["previous_sha"]:
            raise ValueError("Previous branch modified")
        for i in range(1, load("branch-complete.json")["attempts"]+1):
            row = load(f"measurement-{i:03d}/observation.json")
            if row["branch_protocol_sha"] != fingerprint(plan):
                raise ValueError("Branch receipt mismatch")
            if plan["mode"] == "adaptive":
                decision = load(f"decision-{i:03d}.json")
                if (decision["telemetry"] != row["result"]["measurement_only"]
                        or any(row[k] != decision["proposal"][k] for k in ("config","forecast","route","forecast_origin"))):
                    raise ValueError("Decision mismatch")
            attempts.append(row)
    else:
        protocol, base = load("protocol.json"), load("reference.json")
        prior, attempts = protocol["history"], []
        for i in range(1, load("complete.json")["attempts"]+1):
            row = load(f"trial-{i:03d}/observation.json")
            audit = load(f"proposal-{i:03d}.json")
            _, forecast, digest = harvest(row["config"], audit)
            if forecast != row["forecast"] or digest != row["proposal_sha"]:
                raise ValueError("Proposal mismatch")
            chosen = next(item for item in audit["ranking"] if item["selected"])
            attempts.append(dict(row, forecast_origin="pre_run", route=audit["route"],
                                 decision_step_seconds=chosen.get("decision_step_seconds")))
    return evaluate(protocol["context"], dict(config=protocol["base"], result=base), prior, attempts,
                    require_reward=protocol.get("require_reward", True),
                    max_peak_gib=protocol.get("max_peak_gib"),
                    separate_learning=protocol.get("max_peak_gib") is not None, **options)


def compare_campaigns(guided, control):
    """Compare adaptive campaigns with one shared sealed, fixed-space protocol."""
    import json
    from rsi.evaluate.search_metrics import compare_curves

    def load(directory, file):
        return json.loads((directory / file).read_text(encoding="utf-8"))

    a, b = [load(p, "protocol.json") for p in (guided, control)]
    if (a.get("random_control") or b.get("random_control") is not True
            or any(p.get(field) for p in (a, b)
                   for field in ("evolve_neighbors", "boundary", "gain_audit", "stop_above_rate", "evolution"))
            or a != {k: v for k, v in b.items() if k != "random_control"}):
        raise ValueError("Comparison requires matched guided and memory-safe random protocols")
    base = load(guided, "reference.json")
    if base != load(control, "reference.json"):
        raise ValueError("Comparison requires the same measured baseline")
    if not all(load(p, "complete.json")["integrity"] for p in (guided, control)):
        raise ValueError("Both campaigns must have verified integrity")
    runs = {name: campaign_report(p) for name, p in (("guided", guided), ("random", control))}
    result = compare_curves({name: run["curve"] for name, run in runs.items()})
    for score in result["scores"].values():
        score["best_throughput"] = base["throughput"]*(1+score["gain"])
    return dict(result, arms=runs)


def compare_recovery(report, published, parent_baseline):
    """Include original parent costs and gains, never its inherited training history."""
    from rsi.evaluate.search_metrics import compare_curves
    curves = {}
    for name, run in published["runs"].items():
        curves[name] = [dict(seconds=v["candidate_seconds"], gain=v["best_gain_percent"]/100)
                        for v in run["rows"]]
    if published["runs"]["warm_evolved"]["baseline"] != parent_baseline:
        raise ValueError("Historical baseline differs from stopped parent")
    curve = curves.pop("warm_evolved")
    last = curve[-1]
    curves["warm_plus_recovery"] = curve + [
        dict(seconds=last["seconds"]+v["seconds"], gain=max(last["gain"], v["gain"]))
        for v in report["curve"]]
    return compare_curves(curves)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--reference-rate", type=float)
    cli.add_argument("--horizon", type=float)
    cli.add_argument("--historical-comparison", type=Path)
    cli.add_argument("--random-control", type=Path, help="Compare against a matched fixed-space random campaign")
    args = cli.parse_args()
    historical = args.historical_comparison
    del args.historical_comparison
    control = args.random_control
    del args.random_control
    if control and any(v is not None for v in (historical, args.horizon, args.reference_rate)):
        cli.error("--random-control uses the common measured horizon")
    report = compare_campaigns(args.directory, control) if control else campaign_report(**vars(args))
    if historical:
        plan = json.loads((args.directory / "branch-protocol.json").read_text())
        baseline = json.loads((Path(plan["parent"]) / "reference.json").read_text())
        report["historical_candidate_cost"] = compare_recovery(report, json.loads(historical.read_text()), baseline)
    print(json.dumps(report, indent=2, allow_nan=False))
