"""Deterministic, prefix-only model selection from measured campaign feedback.

This evolves calibration models, not hardware specifications or training code.
Old observations can train a new version, but reconstructed forecasts are always
labelled replay evidence. No in-sample fit is used as a validation score.
"""
import math
import statistics
from functools import cached_property

from rsi.analyze.physics import predict
from rsi.core.identity import fingerprint, key
from rsi.core.metrics import eligible
from rsi.knowledge.feedback import FeedbackModel, analytical, similarity

VERSION = "feedback-evolution-v8"
EXPERTS = ("global", "local", "regime", "constant")
REGIME_FIELDS = ("param_offload", "optimizer_offload", "tp", "pp", "ep", "rollout_tp")
FAST_RATE_FRACTION = .95
RANK_TIE_FRACTION = .005
MAX_RANK_GAP_FRACTION = .05
MIN_RANK_PAIRS = 3
MIN_RANK_ACCURACY = 2/3


def regime(raw):
    return tuple(raw["config"][k] for k in REGIME_FIELDS)


def nearby(a, b):
    x, y = a["config"], b["config"]
    fields = ("etp", "sequence_parallel", "rollout_pp", "free_cache", "dynamic_batch",
              "recompute_granularity", "recompute_method", "overlap_grad_reduce",
              "max_seqs", "prefill_tokens", "cpu_optimizer_fraction", "distributed_optimizer")
    return (regime(a) == regime(b) and all(x.get(k) == y.get(k) for k in fields)
            and abs(x["kv_utilization"] - y["kv_utilization"]) <= .075001
            and abs((x.get("recompute_layers") or 0) - (y.get("recompute_layers") or 0)) <= 4
            and a["derived"]["micro_tokens"] == b["derived"]["micro_tokens"])


def nearby_memory(raw, old, stage):
    if stage not in ("gen", "parameter_load"):
        return nearby(raw, old)
    if regime(raw) != regime(old):
        return False
    fields = ("etp", "rollout_pp", "rollout_ep", "free_cache", "enforce_eager", "max_seqs",
              "prefill_tokens", "cpu_optimizer_fraction", "distributed_optimizer")
    if any(raw["config"].get(k) != old["config"].get(k) for k in fields):
        return False
    ranks, prior = raw["memory"][stage]["ranks"], old["memory"][stage]["ranks"]
    return all(abs(value-b["components_gib"][name]) <= max(.25, .075*value)
               for a, b in zip(ranks, prior)
               for name, value in a["components_gib"].items())


def local_errors(raw, history, fallback, stage=None):
    local = [e for e in history if nearby_memory(raw, e["raw"], stage)]
    distinct = len({key(e["raw"]["config"]) for e in local})
    return (local if distinct >= 3 else fallback), distinct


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


def dominates_failure(raw, old, stage):
    """Only propagate across an unchanged layout and comparable controls."""
    mutable = {"kv_utilization", "recompute_method", "recompute_layers", "micro_tokens", "micro_batch"}
    if any(v != old["config"].get(k) for k, v in raw["config"].items() if k not in mutable):
        return False
    phases = [stage] if stage in raw["memory"] else list(raw["memory"])
    for phase in phases:
        for new, prior in zip(raw["memory"][phase]["ranks"], old["memory"][phase]["ranks"]):
            if any(new["components_gib"][k] < v for k, v in prior["components_gib"].items()):
                return False
    return True


def transition_budget(raw, rows, margin):
    required = ("parameter_load", "gen", "update_actor")
    gaps = []
    for row, old, labels in rows:
        if regime(raw) != regime(old) or row["result"].get("missing_stages"):
            continue
        if "peak" in labels and all("memory:"+p in labels for p in required):
            gaps.append(max(0., labels["peak"] - max(labels["memory:"+p] for p in required)))
    # Bound one staging chunk per switch, capped by the source residency.
    sync = raw["memory"]["weight_sync"]["ranks"]
    buffers = [r["components_gib"] for r in sync]
    reload = max(min(b["actor_weights"], b["reshard_buffer"]) for b in buffers) if raw["config"]["param_offload"] else 0.
    reshard = max(b["reshard_buffer"] for b in buffers)
    return dict(reload_gib=reload, reshard_gib=reshard, samples=len(gaps),
                unexplained_gib=max(gaps, default=0.),
                reserve_gib=max([margin, reload, reshard] + gaps))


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
            if anchor and all(k in anchor for k in ("tokens", "throughput", "hbm_gib")):
                if not eligible(row["result"], anchor, context["hardware"]["capacity_gib"], require_reward=False):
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
            model.rows = self.rows[:len(prefix)]  # Use only comparable, successful measurements.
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
                                        "forecasts": forecasts, "recorded": recorded,
                                        "index": len(prefix),
                                        "saved_upper_peak_gib": (row.get("forecast") or {}).get("upper_peak_gib")})
            prefix.append(row)

    def selection(self, target):
        scores = self.scores.get(target, {})
        prospective = [e for e in self.errors if e["target"] == target and e["recorded"]]
        if target == "step" and len(prospective) >= 3:
            scores = {k: [loss(e["forecasts"][k], e["actual"], target) for e in prospective] for k in EXPERTS}
        means = {k: statistics.mean(v) for k, v in scores.items()}
        count = len(scores.get("global", []))
        selected = "global"
        if count >= 3:
            best = min(EXPERTS, key=lambda k: means[k])
            # A lower symmetric MAE alone cannot justify worsening underprediction.
            memory_ok = True
            if memory_target(target):
                errors = [e for e in self.errors if e["target"] == target]
                under = {k: [max(0., e["actual"]-e["forecasts"][k]) for e in errors] for k in EXPERTS}
                memory_ok = (statistics.mean(under[best]) <= statistics.mean(under["global"])
                             and max(under[best]) <= max(under["global"]))
            if means[best] < means["global"]*.9 and memory_ok:
                selected = best
        return {"selected": selected, "samples": count, "errors": means,
                "recorded_samples": sum(e["recorded"] for e in self.errors if e["target"] == target),
                "score_scope": "prospective" if target == "step" and len(prospective) >= 3 else "prefix_replay_and_recorded",
                "rule": ">=3 errors and 10% lower MAE; memory also requires no worse mean/max underprediction"}

    def memory_validation(self):
        errors = [e for e in self.errors if e["target"] == "peak"]
        def summarize(rows):
            return {k: {"samples": len(rows),
                        "mean_underprediction_gib": statistics.mean(max(0., e["actual"]-e["forecasts"][k]) for e in rows) if rows else None,
                        "max_underprediction_gib": max((max(0., e["actual"]-e["forecasts"][k]) for e in rows), default=None),
                        "underprediction_fraction": sum(e["actual"] > e["forecasts"][k] for e in rows)/len(rows) if rows else None}
                    for k in EXPERTS}
        upper = [e for e in errors if e["recorded"] and isinstance(e.get("saved_upper_peak_gib"), (int,float))
                 and math.isfinite(e["saved_upper_peak_gib"])]
        misses = [max(0., e["actual"]-e["saved_upper_peak_gib"]) for e in upper]
        return {"all_prefix_errors": summarize(errors),
                "prospective_only": summarize([e for e in errors if e["recorded"]]),
                "prospective_upper_bound": {"samples": len(upper),
                    "violation_fraction": sum(v > 0 for v in misses)/len(misses) if misses else None,
                    "mean_excess_gib": statistics.mean(misses) if misses else None,
                    "max_excess_gib": max(misses, default=None)},
                "selection": self.selection("peak")}

    def diagnostics(self):
        targets = {e["target"] for e in self.errors}
        phases = {t: self.selection(t) for t in sorted(targets) if t not in ("step", "peak") and not memory_target(t)}
        priority = sorted(phases, key=lambda t: phases[t]["errors"].get(phases[t]["selected"], 0), reverse=True)
        return {"phase_error_priority": priority, "phase_validation": phases,
                "next_measurements": [
                    "Collect per-stage allocated/reserved HBM and allocation-failure stage; aggregate peaks cannot identify residency",
                    "Profile " + (priority[0] if priority else "unmeasured phases") + " before changing kernel/transfer coefficients",
                    "Retain coverage and historical neighbors until fast-candidate ordering passes the gate"],
                "parameter_update_scope": "phase residuals and expert selection; hardware bandwidth/compute specifications unchanged"}

    @cached_property
    def fast_rank_evidence(self):
        baseline = self.rows[0][0]["result"] if self.rows else {}
        base_rate = baseline.get("throughput", 0)
        limit = self.context["hardware"]["capacity_gib"]-self.context["runtime"]["safety_margin_gib"]
        candidates, seen = [], set()
        for error in self.errors:
            if error["target"] != "step" or not error["recorded"]:
                continue
            row, raw, _ = self.rows[error["index"]]
            config = key(raw["config"])
            result = row["result"]
            if config in seen or config == key(self.rows[0][1]["config"]):
                continue
            seen.add(config)
            rate, tokens = result.get("throughput", 0), result.get("tokens", 0)
            if (base_rate > 0 and baseline.get("tokens", 0) > 0 and rate >= FAST_RATE_FRACTION*base_rate and tokens > 0
                    and eligible(result, baseline, limit, require_reward=False)):
                candidates.append((error, config, rate, tokens))

        hits = dict.fromkeys(EXPERTS, 0)
        compared = set()
        pairs = 0
        prefix_seen = set()
        prefix_end = 0
        prefix = FeedbackModel(self.context, [])
        for i, (a, a_key, a_rate, a_tokens) in enumerate(candidates):
            cut = a["index"]
            prefix_seen.update(key(raw["config"]) for _, raw, _ in self.rows[prefix_end:cut])
            prefix_end = cut
            if a_key in prefix_seen:
                continue
            prefix.rows = self.rows[:cut]
            for b, b_key, b_rate, b_tokens in candidates[i+1:]:
                if b_key in prefix_seen or max(a_tokens, b_tokens)/min(a_tokens, b_tokens) > 1.05:
                    continue
                gap = math.log(b_rate/a_rate)
                if not math.log1p(RANK_TIE_FRACTION) < abs(gap) <= math.log1p(MAX_RANK_GAP_FRACTION):
                    continue
                # Score both candidates using the earlier, frozen training prefix.
                # The later forecast receipt attests the run, not this reconstructed forecast.
                forecasts = experts(prefix, b["raw"], "step")
                for name in EXPERTS:
                    predicted_gap = math.log(a["forecasts"][name]/forecasts[name])
                    hits[name] += predicted_gap*gap > 0
                pairs += 1
                compared.update((a_key, b_key))
        return {"eligible_configs": len(candidates), "compared_configs": len(compared), "pairs": pairs,
                "accuracy": {k: v/pairs if pairs else None for k, v in hits.items()},
                "minimum_rate_fraction": FAST_RATE_FRACTION, "tie_fraction": RANK_TIE_FRACTION,
                "maximum_gap_fraction": MAX_RANK_GAP_FRACTION,
                "required_pairs": MIN_RANK_PAIRS, "required_accuracy": MIN_RANK_ACCURACY,
                "comparison": "Earlier shared prefix, reconstructed expert scores on recorded trials"}

    def validation(self):
        report = super().validation()
        choice = self.selection("step")
        recorded = [e for e in self.errors if e["target"] == "step" and e["recorded"]]
        errors = {k: statistics.mean(loss(e["forecasts"][k], e["actual"], "step") for e in recorded)
                  for k in EXPERTS} if recorded else {}
        selected = choice["selected"]
        fast = self.fast_rank_evidence
        step_ok = (len(recorded) >= 3 and selected != "constant" and errors[selected] < errors["constant"]*.9)
        rank_ok = fast["pairs"] >= MIN_RANK_PAIRS and fast["accuracy"][selected] >= MIN_RANK_ACCURACY
        trusted = step_ok and rank_ok
        report.update(ranking_trusted=trusted, evolution_step=choice,
                      prospective_rank_gate={"samples": len(recorded), "log_mae": errors,
                          "required_samples": 3, "required_reduction": .1,
                          "step_passed": step_ok, "fast_order_passed": rank_ok,
                          "fast_order": fast,
                          "rule": "Step error and fast ordering must both pass; replay cannot enable ranking"},
                      memory_validation=self.memory_validation())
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
        scoped, distinct = local_errors(raw, errors, scoped)
        scope = "local" if distinct >= 3 else ("regime" if len(matched) >= 2 else "global")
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
            propagate = dominates_failure(raw, old, observed.get("oom_stage"))
            bounds.append({"dominates_failure": propagate, "config": row["config"], "stage": observed.get("oom_stage", "unknown"),
                           "lower_bound_gib": observed.get("hbm_gib"), "exact_match": exact})
        aggregate = values["peak"] + error
        limits = {"aggregate": aggregate}
        for phase, info in result["stage_memory"].items():
            target = "memory:" + phase
            if not info["measured_stage_samples"]:
                info.update(active=False, upper_gib=None)
                continue
            # The first label calibrates the offset. Its uncalibrated analytical
            # error is not an out-of-sample residual of a calibrated predictor.
            history = [e for e in self.errors if e["target"] == target]
            if len(history) == info["measured_stage_samples"]:
                history = history[1:]
            regional = [e for e in history if regime(e["raw"]) == regime(raw)]
            use_region = len(regional) >= 3
            checks = regional if use_region else history
            checks, stage_count = local_errors(raw, history, checks, phase)
            name = choices[target]["selected"]
            margin = max([self.context["runtime"]["memory_uncertainty_gib"]] +
                         [e["actual"] - e["forecasts"][name] for e in checks])
            limits[phase] = info["estimated_gib"] + margin
            info.update(active=True, upper_gib=limits[phase], error_gib=margin,
                        scope="local" if stage_count >= 3 else ("regime" if use_region else "global"),
                        validation_samples=len(checks))
        floor = self.context["runtime"]["memory_uncertainty_gib"]
        transition = transition_budget(raw, self.rows, floor)
        anchors = [labels["memory:update_actor"] + analytical(raw, "memory:update_actor")
                   - analytical(old, "memory:update_actor") for _, old, labels in self.rows
                   if "memory:update_actor" in labels and regime(old) == regime(raw)]
        if anchors:
            limits["activation_delta"] = max(anchors) + floor
        active = [v["estimated_gib"] for v in result["stage_memory"].values() if v["active"]]
        if active:
            limits["transition"] = max(active + anchors) + transition["reserve_gib"]
        if any(b["dominates_failure"] for b in bounds):
            limits["oom_dominance"] = self.context["hardware"]["capacity_gib"] + .001
        # Empirical asymmetric envelope, with a fixed floor. Censored device
        # failures and stage vetoes remain independent of local calibration.
        over = max([floor] + [e["forecasts"][expert]-e["actual"] for e in scoped])
        result["peak_interval"] = dict(lower_gib=max(0., values["peak"]-over),
                                       upper_gib=aggregate, scope=scope, samples=len(scoped),
                                       distinct_local_configs=distinct)
        result.update(transition=transition, memory_error_gib=error, aggregate_upper_gib=aggregate,
                      upper_peak_gib=max(limits.values()), limiting_stage=max(limits, key=limits.get),
                      memory_bounds_gib=limits)
        result["evolution"] = {"version": VERSION, "revision": self.revision,
                               "experts": shadows, "selection": choices,
                               "memory_error_scope": scope,
                               "memory_error_samples": len(scoped), "censored_oom": bounds,
                               "memory_validation": self.memory_validation(),
                               "diagnostics": self.diagnostics(),
                               "limits": ["Replay validation is not prospective evidence",
                                          "Memory upper bound is heuristic, not a capacity guarantee",
                                          "Phase residuals do not identify compute or bandwidth separately"]}
        return result
