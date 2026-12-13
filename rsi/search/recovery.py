"""Adaptive recovery over the parent space, without changing its safety margin."""
from rsi.analyze.inputs import apply_candidate
from rsi.core.identity import fingerprint
from rsi.core.metrics import eligible
from rsi.knowledge.evolution import EvolvingFeedbackModel
from rsi.knowledge.feedback import similarity


def choose(protocol, baseline, prior, probes, final=False):
    context = protocol["context"]
    cap = context["hardware"]["capacity_gib"]
    threshold = cap - context["runtime"]["safety_margin_gib"]
    anchor = dict(task_id=protocol["task_id"], config=protocol["base"], result=baseline)
    records = [anchor] + prior + probes
    model = EvolvingFeedbackModel(context, records)
    def identity(config):
        return fingerprint(apply_candidate(context["script"], config))
    failed = {identity(r["config"]) for r in records if not eligible(r["result"], baseline, cap)
              or r["result"]["hbm_gib"] > threshold}
    measured = {identity(r["config"]) for r in probes if eligible(r["result"], baseline, cap)
                and not r["result"].get("missing_stages", ["unknown"])
                and all(r["result"].get("stage_hbm_gib", {}).get(s, 0) > 0
                        for s in ("gen", "update_actor", "parameter_load"))}
    visited = {identity(r["config"]) for r in probes}
    raw_probes = [raw for row, raw, _ in model.rows if identity(row["config"]) in measured]
    speeds = {identity(r["config"]): r["result"]["throughput"] for r in records
              if not r["result"].get("measurement_only") and eligible(r["result"], baseline, cap)}
    trusted = model.validation()["ranking_trusted"]
    route = ("trusted_step" if trusted else "retest_measured_rate") if final else "stage_coverage"
    audit = dict(revision=model.revision, threshold_gib=threshold, route=route, candidates=[],
                 validation=model.validation(), full_probes=len(measured))
    choices = []
    for config in protocol["space"] + [protocol["base"]]:
        key = identity(config)
        f = model.prediction(config)
        reasons = [s for s, bound in f["memory_bounds_gib"].items() if bound > threshold]
        if key in failed:
            reasons.append("failed_or_over_limit")
        if f["raw"]["derived"]["rollout_concurrency_per_replica"] < 1:
            reasons.append("concurrency")
        if final and key not in measured:
            reasons.append("not_fully_measured")
        if not final and key in visited:
            reasons.append("already_probed")
        if final:
            score = -f["step_seconds"] if trusted else speeds.get(key, 0.)
        else:
            score = 1 - max((similarity(f["raw"], old) for old in raw_probes), default=0.)
        audit["candidates"].append(dict(config=config, bounds=f["memory_bounds_gib"],
                                        blocked_by=reasons, score=score))
        if not reasons:
            choices.append((score, -f["upper_peak_gib"], key, config, f))
    audit["safe_count"] = len(choices)
    if not choices:
        return None, audit
    _, _, _, config, forecast = max(choices, key=lambda x: x[:3])
    return dict(config=config, forecast=forecast, forecast_origin="pre_run", route=route), audit
