"""Deterministic, prefix-only model selection from measured campaign feedback.

This evolves calibration models, not hardware specifications or training code.
Old observations can train a new version, but reconstructed forecasts are always
labelled replay evidence. No in-sample fit is used as a validation score.
"""
import math
import statistics

from rsi.analyze.physics import predict
from rsi.core.identity import fingerprint, key
from rsi.core.metrics import eligible
from rsi.knowledge.feedback import FeedbackModel, analytical, similarity

VERSION = "feedback-evolution-v1"
EXPERTS = ("global", "local", "regime", "constant")
REGIME_FIELDS = ("param_offload", "optimizer_offload", "tp", "pp", "ep", "rollout_tp")


def regime(raw):
    return tuple(raw["config"][k] for k in REGIME_FIELDS)


def memory_target(target):
    return target == "peak" or target.startswith("memory:")


def loss(predicted, actual, target):
    return abs(predicted-actual) if memory_target(target) else abs(math.log(predicted/actual))


def experts(model, raw, target):
    global_value, _ = model.calibration(raw, target)
    local_value, _ = model.calibration(raw, target, True)
    samples = [(old, values[target]) for _, old, values in model.rows if target in values]
    matched = [(old, value) for old, value in samples if regime(old) == regime(raw)]
    regional = global_value
    if matched:
        if memory_target(target):
            regional = max(.001, analytical(raw, target) + statistics.median(
                value-analytical(old, target) for old, value in matched))
        else:
            adjustment = statistics.median(math.log(value/analytical(old, target)) for old, value in matched)
            regional = analytical(raw, target)*math.exp(max(-8., min(8., adjustment)))
    return {"global": global_value, "local": local_value, "regime": regional,
            "constant": statistics.median(value for _, value in samples) if samples else analytical(raw, target)}


class EvolvingFeedbackModel(FeedbackModel):
    def __init__(self, context, records):
        super().__init__(context, records)
        anchor = next((r["result"] for r, _, _ in self.rows if r["result"].get("status") == "ok"), None)
        for row, _, measured in self.rows:
            for value in measured.values():
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Evolution requires finite positive measurements")
            for name in ("step_seconds", "tokens_per_step", "hbm_gib"):
                value = row["result"].get(name)
                if row["result"].get("status") == "ok" and value is not None:
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                        raise ValueError(f"Invalid measured {name}")
            if anchor and all(k in anchor for k in ("tokens", "reward", "throughput", "hbm_gib")):
                if not eligible(row["result"], anchor, context["hardware"]["capacity_gib"]):
                    measured.clear()
        # Measurements, not forecasts, determine the revision. Replaying a
        # saved revision produces identical predictions and decisions.
        self.revision = fingerprint({"version": VERSION, "context": context,
                                     "records": [{k: row[k] for k in ("config", "result")} for row, _, _ in self.rows]})
        self.scores = {}
        self.errors = []
        prefix = []
        for row, raw, measured in self.rows:
            for value in measured.values():
                if not math.isfinite(value) or value <= 0:
                    raise ValueError("Evolution requires finite positive measurements")
            model = FeedbackModel(context, prefix)
            model.rows = self.rows[:len(prefix)]  # Keep rejected quality/workload out of calibration.
            saved = (row.get("forecast") or {}).get("evolution", {})
            prefix_revision = fingerprint({"version": VERSION, "context": context,
                                          "records": [{k: r[k] for k in ("config", "result")} for r in prefix]})
            # The first measurement is the calibration anchor, never a score.
            if prefix:
                for target, actual in measured.items():
                    forecasts = experts(model, raw, target)
                    recorded = (row.get("forecast_origin") != "retrospective_prefix_replay"
                                and saved.get("version") == VERSION and saved.get("revision") == prefix_revision
                                and saved.get("experts", {}).get(target) == forecasts)
                    for name, value in forecasts.items():
                        self.scores.setdefault(target, {}).setdefault(name, []).append(loss(value, actual, target))
                    self.errors.append({"target": target, "raw": raw, "actual": actual,
                                        "forecasts": forecasts, "recorded": recorded})
            prefix.append(row)

    def selection(self, target):
        scores = self.scores.get(target, {})
        means = {k: statistics.mean(v) for k, v in scores.items()}
        count = len(scores.get("global", []))
        selected = "global"
        if count >= 3:
            best = min(EXPERTS, key=lambda k: means[k])
            if means[best] < means["global"]*.9:
                selected = best
        return {"selected": selected, "samples": count, "errors": means,
                "recorded_samples": sum(e["recorded"] for e in self.errors if e["target"] == target),
                "rule": ">=3 prefix-only errors and >=10% reduction vs global; separate gate per target"}

    def diagnostics(self):
        targets = {e["target"] for e in self.errors}
        phases = {t: self.selection(t) for t in sorted(targets) if t not in ("step", "peak") and not memory_target(t)}
        priority = sorted(phases, key=lambda t: phases[t]["errors"].get(phases[t]["selected"], 0), reverse=True)
        return {"phase_error_priority": priority, "phase_validation": phases,
                "next_measurements": [
                    "Collect per-stage allocated/reserved HBM and allocation-failure stage; aggregate peaks cannot identify residency",
                    "Profile " + (priority[0] if priority else "unmeasured phases") + " before changing kernel/transfer coefficients",
                    "Retain coverage exploration until step predictor beats the constant control"],
                "parameter_update_scope": "phase residuals and expert selection; hardware bandwidth/compute specifications unchanged"}

    def validation(self):
        report = super().validation()
        choice = self.selection("step")
        trusted = choice["samples"] < 3 or (
            choice["selected"] != "constant" and
            choice["errors"][choice["selected"]] < choice["errors"]["constant"])
        report.update(ranking_trusted=trusted, evolution_step=choice)
        return report

    def prediction(self, config):
        result = super().prediction(config)
        raw = result["raw"]
        target_names = ["step", "peak", *raw["critical_phases"], *("memory:"+p for p in raw["memory"])]
        shadows = {t: experts(self, raw, t) for t in target_names}
        choices = {t: self.selection(t) for t in target_names}
        values = {t: shadows[t][choices[t]["selected"]] for t in target_names}
        result["step_seconds"] = values["step"]
        phase_total = sum(values[p] for p in raw["critical_phases"])
        result["phases"] = {p: values[p]*values["step"]/phase_total for p in raw["critical_phases"]}
        result["throughput"] = raw["tokens_per_step"]/values["step"]/raw["config"]["cards"]
        result["bottleneck"] = max(result["phases"], key=result["phases"].get)
        result["peak_gib"] = values["peak"]
        for p in raw["memory"]:
            result["stage_memory"][p]["estimated_gib"] = values["memory:"+p]
        # One-sided residuals for the CURRENT expert, scoped by residency and
        # layout. Use global errors until two matching validation samples exist.
        errors = [e for e in self.errors if e["target"] == "peak"]
        matched = [e for e in errors if regime(e["raw"]) == regime(raw)]
        scoped = matched if len(matched) >= 2 else errors
        expert = choices["peak"]["selected"]
        error = max([self.context["runtime"]["memory_uncertainty_gib"]] +
                    [max(0., e["actual"]-e["forecasts"][expert]) for e in scoped])
        bounds = []
        for row, old, _ in self.rows:
            observed = row["result"]
            if observed.get("status") != "oom" or observed.get("oom_kind") != "device":
                continue
            exact = key(raw["config"]) == key(old["config"])
            if exact:
                # Never recommend a measured device-OOM configuration unchanged.
                error = max(error, self.context["hardware"]["capacity_gib"] + .001-values["peak"])
            if regime(raw) == regime(old):
                lower = observed.get("hbm_gib", 0)
                if not isinstance(lower, (int, float)) or not math.isfinite(lower) or lower < 0:
                    raise ValueError("Invalid censored memory measurement")
                gap = max(0., lower-experts(self, old, "peak")[expert])
                error = max(error, similarity(raw, old)**4*gap)
            bounds.append({"config": row["config"], "stage": observed.get("oom_stage", "unknown"),
                           "lower_bound_gib": observed.get("hbm_gib"), "exact_match": exact})
        result.update(memory_error_gib=error, upper_peak_gib=values["peak"]+error)
        result["evolution"] = {"version": VERSION, "revision": self.revision,
                               "experts": shadows, "selection": choices,
                               "memory_error_scope": "regime" if len(matched) >= 2 else "global",
                               "memory_error_samples": len(scoped), "censored_oom": bounds,
                               "diagnostics": self.diagnostics(),
                               "limits": ["Replay validation is not prospective evidence",
                                          "Memory upper bound is heuristic, not a capacity guarantee",
                                          "Phase residuals do not identify compute or bandwidth separately"]}
        return result
