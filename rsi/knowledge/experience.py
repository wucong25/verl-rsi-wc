"""Build scoped, provenance-checked experience from sealed campaigns."""
from pathlib import Path
from typing import Any

from rsi.analyze.bottleneck_analyzer import diagnose
from rsi.analyze.inputs import apply_candidate, load_document, task_id
from rsi.cli.efficiency import campaign_report
from rsi.core.identity import fingerprint
from rsi.evaluate.checks import performance_checks
from rsi.runtime.runtime_collector import collect


def scope(protocol: dict[str, Any]) -> dict[str, str]:
    context = protocol["context"]
    return {"task": protocol["task_id"], "model": fingerprint(context["model"]),
            "hardware": fingerprint(context["hardware"]), "execution": fingerprint(protocol["seal"]["target"]),
            "workload": fingerprint(context["runtime"])}


def ingest(run: Path) -> list[dict[str, Any]]:
    protocol = load_document(run/"protocol.json")
    complete = load_document(run/"complete.json")
    context = protocol["context"]
    if protocol["task_id"] != task_id(context) or not complete.get("integrity"):
        raise ValueError("Require an intact workload-matched campaign")
    baseline = load_document(run/"reference.json")
    if load_document(run/"baseline-receipt.json")["sha256"] != fingerprint(baseline):
        raise ValueError("Baseline receipt mismatch")
    coverage = campaign_report(run)
    if len(coverage["curve"]) != complete["attempts"]:
        raise ValueError("Campaign attempts differ from evidence")
    limit = protocol.get("max_peak_gib", context["hardware"]["capacity_gib"])
    evaluator = performance_checks(limit, require_reward=protocol.get("require_reward", True))
    records = []
    for index, point in enumerate(coverage["curve"], 1):
        evidence = f"trial-{index:03d}/observation.json"
        row = load_document(run/evidence)
        verdict = load_document(run/f"turns/{index:04d}/verdict.json")
        proof = fingerprint(row)
        if verdict["observation_sha256"] != proof:
            raise ValueError(f"Observation receipt mismatch for turn {index}")
        result = row["result"]
        forecast = row.get("forecast") if point["forecast_verified"] else None
        if result.get("status") == "ok" and evaluator.evaluate(result, baseline).passed:
            outcome = "qualified_measurement"
        else:
            outcome = "failure_or_quality_rejection"
        records.append({"id": proof, "scope": scope(protocol), "evidence": evidence,
                        "protocol_sha256": fingerprint(protocol),
                        "profile": apply_candidate(context["script"], row["config"]),
                        "baseline_config": protocol["base"], "action": row["config"],
                        "diagnosis": diagnose(collect(result))["primary"], "route": point["route"],
                        "status": result["status"], "outcome": outcome,
                        "elapsed_seconds": result["elapsed_seconds"],
                        "measurement_only": bool(result.get("measurement_only") or result.get("gain_audit")),
                        "reward": result.get("reward"), "actual_hbm_gib": result.get("hbm_gib"),
                        "gain": result["throughput"]/baseline["throughput"]-1 if outcome == "qualified_measurement" else None,
                        "forecast_verified": forecast is not None,
                        "step_residual_seconds": result["step_seconds"]-forecast["step_seconds"]
                        if forecast and result.get("step_seconds") is not None else None})
    return records


def retrieve(records: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    requested = scope(protocol)
    direct, transfer, excluded = [], [], 0
    for row in records:
        origin = row["scope"]
        if origin == requested:
            direct.append(row)
        elif all(origin[k] == requested[k] for k in ("model", "hardware", "execution")):
            # Compatible hardware/software can inform hypotheses. A different
            # task never contributes a validation row or a safety allowance.
            transfer.append(row)
        else:
            excluded += 1
    return {"scope": requested, "exact_task_experiences": direct,
            "cross_task_hypotheses": transfer, "excluded_incompatible": excluded}
