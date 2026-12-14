"""Audit false exclusions and score a separate, measurement-only campaign."""
from rsi.analyze.physics import predict
from rsi.core.identity import key
from rsi.knowledge.evolution import EvolvingFeedbackModel, nearby


def audit_rejections(model, threshold):
    """Condition on successfully measured, in-budget observations, never unknowns."""
    examples, prefix = [], []
    for row, raw, labels in model.rows:
        if prefix and 0 < labels.get("peak", 0) <= threshold:
            prior = EvolvingFeedbackModel(model.context, prefix)
            forecast = prior.prediction(row["config"])
            saved = row.get("forecast") or {}
            recorded = (row.get("forecast_origin") != "retrospective_prefix_replay"
                        and saved == forecast)
            examples.append(dict(config=row["config"], actual_gib=labels["peak"],
                                 upper_gib=forecast["upper_peak_gib"],
                                 reason=forecast["limiting_stage"], recorded=recorded,
                                 rejected=forecast["upper_peak_gib"] > threshold))
        prefix.append(row)
    def rates(rows):
        n = len(rows)
        misses = sum(r["rejected"] for r in rows)
        return dict(n=n, false_rejections=misses, rate=misses/n if n else None)
    # Current retest decisions see the full history. Keep this in-sample
    # diagnostic separate from prefix errors, deduplicating repeated configs.
    groups = {}
    for row, raw, labels in model.rows[1:]:
        groups.setdefault(key(raw["config"]), []).append((row, labels))
    blocked = []
    checked = 0
    for group in groups.values():
        if not all(0 < values.get("peak", 0) <= threshold for _, values in group):
            continue
        checked += 1
        config = group[0][0]["config"]
        forecast = model.prediction(config)
        if forecast["upper_peak_gib"] > threshold:
            blocked.append(dict(config=config, actual_max_gib=max(v["peak"] for _, v in group),
                                upper_gib=forecast["upper_peak_gib"], reason=forecast["limiting_stage"]))
    return dict(observed_support=rates(examples), recorded_only=rates([e for e in examples if e["recorded"]]),
                current_recheck=dict(checked=checked, blocked=blocked), examples=examples)


def probe_candidate(model, item, threshold, audit):
    """No stage or OOM exceptions. A soft aggregate veto needs an exact safe anchor."""
    f = item["prediction"]
    raw = f["raw"]
    floor = model.context["runtime"]["memory_uncertainty_gib"]
    interval = f["peak_interval"]
    exact = [(row, values) for row, old, values in model.rows
             if key(old["config"]) == key(raw["config"])]
    if (item["blocked"] or any(s != "aggregate" for s in item["blocking_stages"])
            or any(row["result"]["status"] != "ok" or values.get("peak", float("inf")) > threshold
                   for row, values in exact)):
        return None
    measured = max((values["peak"] for _, values in exact), default=None)
    distance = threshold - f["upper_peak_gib"]
    if distance < 0:
        if (measured is None or measured + floor > threshold or -distance > floor
                or f["peak_gib"] > threshold or any(b["exact_match"] for b in f["evolution"]["censored_oom"])):
            return None
    elif distance > floor or interval["scope"] == "local":
        return None
    local = [e for e in audit["examples"] if nearby(raw, predict(model.context, e["config"]))]
    # Beta(1,1) smoothing prevents a single miss from dominating the score.
    risk = (1 + sum(e["rejected"] for e in local)) / (2 + len(local))
    width = interval["upper_gib"] - interval["lower_gib"]
    potential = max(0., item["predicted_gain"] + f["sigma_log_seconds"])
    if potential <= 0:
        return None
    score = potential * (1 + risk) * width / ((1 + abs(distance)) * item["predicted_seconds"])
    return dict(score=score, local_false_rejection_estimate=risk, neighbors=len(local),
                prior_peak_gib=measured, aggregate_exception=distance < 0,
                uncertainty_gib=width, optimistic_gain=potential)
