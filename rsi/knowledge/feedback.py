"""Physics-guided RSI: prospective residual validation, OOM feedback and cost.

No historical winner is special-cased. Feedback may only come from the same
context fingerprint. Learned residuals are enabled by out-of-sample, pre-run
forecasts, not by their training fit. Failed trials have no invented speed.
"""

import copy
import math
import random
import re
import statistics

from rsi.analyze.inputs import apply_candidate, task_id
from rsi.analyze.physics import VERSION, predict
from rsi.core.metrics import eligible
from rsi.core.identity import key


def similarity(a, b):
    # Mechanism features, including interaction-generated phase/memory costs.
    av = [a["phases"][p]["seconds"] for p in a["critical_phases"]] + [a["peak_gib"]]
    bv = [b["phases"][p]["seconds"] for p in b["critical_phases"]] + [b["peak_gib"]]
    distance = sum(math.log((x+.01)/(y+.01))**2 for x, y in zip(av, bv)) / len(av)
    for k in ("param_offload", "optimizer_offload", "recompute_method", "rollout_tp", "tp", "pp", "ep"):
        distance += .15 * (a["config"][k] != b["config"][k])
    return math.exp(-distance/.5)


def classify_oom(text):
    """Use complete traceback blocks, retaining PID separation when available.

    This is versioned independently of v2; historical evidence is never changed.
    Ambiguous interleaved stacks remain unknown. Structured stage telemetry is
    preferable and can be supplied directly by the worker.
    """
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    groups = {}
    for line in text.splitlines():
        pid = re.search(r"\bpid=(\d+)", line)
        groups.setdefault(pid[1] if pid else "unattributed", []).append(line)
    stages, evidence = set(), []
    patterns = {"parameter_load": r"\bin (load_model|load_weights|load_checkpoint|init_model)\b",
                "gen": r"\bin (generate_sequences|execute_model|initialize_kv_cache|_initialize_kv_caches)\b",
                "update_actor": r"\bin (update_actor|update_policy|train_batch|backward_step|optimizer_step)\b"}
    device = re.compile(r"NPU out of memory|CUDA out of memory|ACL_ERROR_RT_MEMORY_ALLOCATION|\b207001\b", re.I)
    found = False
    for pid, lines in groups.items():
        block = []
        for line in lines:
            if "Traceback (most recent call last)" in line:
                block = []
            block.append(line)
            if device.search(line):
                found = True
                stack = "\n".join(block)
                for stage, pattern in patterns.items():
                    matches = re.findall(pattern, stack)
                    if matches:
                        stages.add(stage)
                        evidence.append({"pid": pid, "stage": stage, "frames": sorted(set(matches))})
                block = []
    return {"oom_kind": "device" if found else "unknown",
            "oom_stage": next(iter(stages)) if len(stages) == 1 else "unknown",
            "oom_evidence": evidence, "classifier": VERSION}


def targets(result, prediction):
    """Only measured timings count; aggregate memory is NOT stage telemetry."""
    values = {}
    if result.get("status") != "ok":
        return values
    for stage, seconds in result.get("phases", {}).items():
        if stage in prediction["critical_phases"] and isinstance(seconds, (int, float)) and seconds > 0:
            values[stage] = float(seconds)
    if isinstance(result.get("step_seconds"), (int, float)) and result["step_seconds"] > 0:
        values["step"] = result["step_seconds"]
    elif result.get("throughput", 0) > 0 and result.get("tokens_per_step", 0) > 0:
        values["step"] = result["tokens_per_step"] / result["throughput"] / prediction["config"]["cards"]
    if result.get("hbm_gib", 0) > 0:
        values["peak"] = result["hbm_gib"]
    for phase, value in result.get("stage_hbm_gib", {}).items():
        if phase in prediction["memory"] and isinstance(value, (int, float)) and value > 0:
            values["memory:" + phase] = value
    if result.get("measurement_only"):
        values = {k: v for k, v in values.items() if k == "peak" or k.startswith("memory:")}
    return values


def analytical(raw, target):
    if target == "step":
        return raw["step_seconds"]
    if target == "peak":
        return raw["peak_gib"]
    if target.startswith("memory:"):
        return raw["memory"][target[7:]]["peak_gib"]
    return raw["phases"][target]["seconds"]


class FeedbackModel:
    def __init__(self, context, records):
        self.context, self.rows = context, []
        identity = task_id(context)
        for row in records:
            if row.get("task_id") != identity:
                raise ValueError("Feedback task identity mismatch; cross-task reuse requires explicit remeasurement")
            raw = predict(context, row["config"])
            self.rows.append((row, raw, targets(row["result"], raw)))

    def calibration(self, raw, target, local=False):
        samples = [(row, old, measured[target]) for row, old, measured in self.rows if target in measured]
        if not samples:
            return analytical(raw, target), 0
        memory = target == "peak" or target.startswith("memory:")
        residuals = [(value-analytical(old, target) if memory else math.log(value/max(analytical(old, target), 1e-9)))
                     for _, old, value in samples]
        center = statistics.median(residuals)
        if local:
            weights = [similarity(raw, old)**3 for _, old, _ in samples]
            # Shrink local corrections towards robust global phase calibration.
            center = (center + sum(w*x for w, x in zip(weights, residuals))) / (1 + sum(weights))
        return (max(.001, analytical(raw, target)+center) if memory else
                analytical(raw, target)*math.exp(max(-8., min(8., center)))), len(samples)

    def validation(self):
        pairs, null_errors = [], []
        for row, _, values in self.rows:
            forecast = row.get("forecast") or {}
            if "step" in values and forecast.get("validation_forecasts"):
                f = forecast["validation_forecasts"]
                pairs.append((abs(math.log(f["global"]/values["step"])), abs(math.log(f["local"]/values["step"]))))
                if f.get("constant"):
                    null_errors.append(abs(math.log(f["constant"]/values["step"])))
        glob = statistics.mean(x for x, _ in pairs) if pairs else None
        local = statistics.mean(y for _, y in pairs) if pairs else None
        enabled = len(pairs) >= 3 and local < glob*.9
        null = statistics.mean(null_errors) if null_errors else None
        trusted = len(null_errors) < 3 or min(glob, local if enabled else glob) < null
        return {"prospective_samples": len(pairs), "global_log_mae": glob, "local_log_mae": local,
                "constant_log_mae": null, "ranking_trusted": trusted,
                "local_enabled": enabled, "rule": "local: >=3 forecasts and 10% lower MAE; rank: beat constant after >=3 forecasts"}

    def prediction(self, config):
        raw = predict(self.context, config)
        validation = self.validation()
        local = validation["local_enabled"]
        phases, counts = {}, {}
        for phase in raw["critical_phases"]:
            phases[phase], counts[phase] = self.calibration(raw, phase, local)
        global_step, nstep = self.calibration(raw, "step")
        local_step, _ = self.calibration(raw, "step", True)
        # Preserve calibrated phase proportions and reconcile their total to the
        # separately measured whole-step time, including uninstrumented overhead.
        total = (local_step if local else global_step) if nstep else sum(phases.values())
        factor = total / sum(phases.values())
        phases = {k: v*factor for k, v in phases.items()}
        peak, memory_count = self.calibration(raw, "peak", local)
        stage_memory = {}
        for phase in raw["memory"]:
            value, count = self.calibration(raw, "memory:"+phase, local)
            stage_memory[phase] = {"estimated_gib": value, "measured_stage_samples": count}
        memory_errors, speed_errors = [], []
        for row, _, values in self.rows:
            previous = row.get("forecast") or {}
            if "peak" in values and previous.get("peak_gib"):
                memory_errors.append(abs(values["peak"]-previous["peak_gib"]))
            if "step" in values and previous.get("step_seconds"):
                speed_errors.append(abs(math.log(values["step"]/previous["step_seconds"])))
        sigma = max(.05, statistics.mean(speed_errors) if speed_errors else .25)
        memory_error = max(self.context["runtime"]["memory_uncertainty_gib"], max(memory_errors, default=0))
        censored_gaps = []
        for row, old, _ in self.rows:
            previous = row.get("forecast") or {}
            if row["result"].get("status") == "oom" and row["result"].get("oom_kind") == "device":
                # OOM sampler peak is a lower bound, NOT a regression target.
                # Expand uncertainty near that failure even if its stage is unknown.
                if row["result"].get("hbm_gib") and previous.get("peak_gib"):
                    gap = max(0., row["result"]["hbm_gib"]-previous["peak_gib"])
                    censored_gaps.append(similarity(raw, old)**4 * gap)
        memory_error = max(memory_error, max(censored_gaps, default=0))
        measured_steps = [values["step"] for _, _, values in self.rows if "step" in values]
        return {"raw": raw, "phases": phases, "step_seconds": total,
                "throughput": raw["tokens_per_step"]/total/raw["config"]["cards"],
                "peak_gib": peak, "upper_peak_gib": peak+memory_error,
                "memory_error_gib": memory_error, "stage_memory": stage_memory,
                "sigma_log_seconds": sigma, "bottleneck": max(phases, key=phases.get),
                "calibration_samples": counts | {"step": nstep, "peak": memory_count},
                "validation": validation, "validation_forecasts": {"global": global_step, "local": local_step,
                    "constant": statistics.median(measured_steps) if measured_steps else raw["step_seconds"]}}
