"""Propose configuration axes from attributable performance evidence."""
from rsi.analyze.inputs import ALIASES, EXECUTION_FIELDS
from rsi.core.runtime_observation import RuntimeObservation
from dataclasses import asdict
import math


RULES = (
    ("compute_bound", "update_actor", "compute_utilization_ratio", .8, ("tp", "micro_tokens", "recompute_layers")),
    ("memory_bandwidth_bound", "update_actor", "hbm_utilization_ratio", .8, ("micro_tokens", "recompute_layers")),
    ("communication_bound", "train", "communication_exposed_ratio", .20, ("tp", "ep", "overlap_grad_reduce")),
    ("pipeline_bubble", "train", "pipeline_idle_ratio", .20, ("pp", "micro_tokens")),
    ("cpu_scheduling_bound", "scheduler", "cpu_schedule_exposed_ratio", .20, ("prefill_tokens", "max_seqs")),
    ("queue_imbalance", "gen", "queue_wait_ratio", .20, ("max_seqs", "prefill_tokens")),
    ("resource_contention", "shared", "contention_ratio", .20, ("param_offload", "kv_utilization")),
    ("offload_bound", "train", "offload_exposed_ratio", .20, ("param_offload", "optimizer_offload")),
)
PATHS = {field: path for path, field in ALIASES.items() if path in EXECUTION_FIELDS}
STAGE_AXES = {"gen": ("max_seqs", "prefill_tokens", "rollout_tp", "kv_utilization"),
              "update_actor": ("micro_tokens", "recompute_layers", "overlap_grad_reduce", "tp", "ep"),
              "weight_sync": ("rollout_tp", "tp", "param_offload"), "ref": ("ref_tp", "micro_tokens"),
              "old_log_prob": ("tp", "micro_tokens")}


def trace_hints(trace):
    """Active-time evidence can suggest probes without proving exposed loss."""
    axes_by_kind = {"compute": ("micro_tokens", "tp", "recompute_layers"),
                    "communication": ("tp", "ep", "overlap_grad_reduce"),
                    "h2d": ("param_offload", "optimizer_offload"),
                    "d2h": ("param_offload", "optimizer_offload"),
                    "weight_sync": STAGE_AXES["weight_sync"],
                    "rollout": STAGE_AXES["gen"], "scheduler": ("max_seqs", "prefill_tokens")}
    hints = []
    for kind, seconds in trace.get("active_seconds_by_kind", {}).items():
        if kind in axes_by_kind and seconds > 0:
            axes = axes_by_kind[kind]
            hints.append({"kind": kind, "active_seconds": seconds, "confidence": "activity_only",
                          "actions": [PATHS[a] for a in axes if a in PATHS], "exposed_fraction": None})
    return sorted(hints, key=lambda row: -row["active_seconds"])


def diagnose(observation: RuntimeObservation, peak_limit_gib: float | None = None) -> dict:
    metrics = observation.metrics
    findings = []

    def finding(cause, stage, names, axes, loss=None):
        findings.append(dict(cause=cause, stage=stage, evidence=list(names),
                             measurements={name: asdict(metrics[name]) for name in names},
                             confidence="moderate" if cause in ("dominant_stage", "weight_sync_bound") else "supported",
                             axes=list(axes), actions=[PATHS[a] for a in axes if a in PATHS],
                             exposed_fraction=loss, expected_gain=None))

    for cause, stage, name, threshold, axes in RULES:
        metric = metrics.get(name)
        if metric and metric.kind == "measured" and metric.basis == "step_wall_window" and metric.value >= threshold:
            finding(cause, stage, (name,), axes,
                    metric.value if name in {"communication_exposed_ratio", "pipeline_idle_ratio",
                                             "cpu_schedule_exposed_ratio", "offload_exposed_ratio"} else None)
    low, high, count = (metrics.get(f"rollout.{name}") for name in
                        ("p50_upper_s", "p99_upper_s", "completed_decode_requests"))
    if low and high and count and count.value >= 100 and low.value > 0 and high.value >= 3*low.value:
        finding("rollout_long_tail", "gen", ("rollout.p50_upper_s", "rollout.p99_upper_s",
                                            "rollout.completed_decode_requests"), STAGE_AXES["gen"])
    # Device sensor peaks are lower bounds on instantaneous allocation. A peak
    # close to the configured safety limit is actionable even when no stage is
    # attributable; the fallback must not claim which phase caused it.
    peak = metrics.get("peak_hbm_gib")
    if peak_limit_gib is not None:
        if not math.isfinite(peak_limit_gib) or peak_limit_gib <= 0:
            raise ValueError("Invalid memory safety limit")
        if peak and peak.kind == "measured" and peak.value >= .9 * peak_limit_gib:
            memory_axes = {
                "parameter_load": ("tp", "param_offload", "optimizer_offload"),
                "gen": ("kv_utilization", "max_seqs", "rollout_tp", "prefill_tokens"),
                "update_actor": ("micro_tokens", "recompute_layers", "optimizer_offload", "tp"),
            }
            attributed = [(stage, metrics.get(f"stage.{stage}.hbm_gib")) for stage in memory_axes]
            attributed = [(stage, metric) for stage, metric in attributed
                          if metric and metric.kind == "measured" and metric.value >= .9 * peak_limit_gib]
            if attributed:
                stage, metric = max(attributed, key=lambda pair: pair[1].value)
                names = ("peak_hbm_gib", f"stage.{stage}.hbm_gib")
            else:
                stage, names = "unknown", ("peak_hbm_gib",)
            finding("memory_capacity_bound", stage, names,
                    memory_axes.get(stage, ("micro_tokens", "kv_utilization", "param_offload")))
            findings[-1]["memory_safety_limit_gib"] = peak_limit_gib
            findings[-1]["memory_headroom_gib"] = peak_limit_gib - peak.value
    step = metrics.get("step_seconds")
    stages = [(name, metric) for name, metric in metrics.items()
              if name.startswith("stage.") and name.endswith(".seconds")]
    if stages:
        name, metric = max(stages, key=lambda pair: pair[1].value)
        stage = name.split(".")[1]
        cause = "weight_sync_bound" if stage == "weight_sync" else "dominant_stage"
        finding(cause, stage, (name,), STAGE_AXES.get(stage, ()))
        # Stage wall durations may overlap. Preserve the observed ratio but
        # do not treat it as exposed critical-path loss without causal evidence.
        findings[-1]["stage_wall_fraction"] = (
            metric.value / step.value if step and 0 < step.value >= metric.value else None
        )
    findings.sort(key=lambda row: (row["cause"] != "memory_capacity_bound",
                                   row["confidence"] != "supported", -(row["exposed_fraction"] or 0)))
    return {"primary": findings[0] if findings else None, "secondary": findings[1:],
            "missing": list(observation.missing)}
