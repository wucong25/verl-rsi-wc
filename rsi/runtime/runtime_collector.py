"""Normalize worker-log and explicitly scoped profiler evidence."""
from rsi.core.runtime_observation import Metric, RuntimeObservation


# Ratios use [0,1]. Duration fractions are exposed wall time within the same
# window, never a sum across ranks, operators or overlapped streams.
PROFILE_METRICS = {
    "device_active_ratio", "hbm_utilization_ratio", "compute_utilization_ratio",
    "communication_exposed_ratio", "pipeline_idle_ratio", "cpu_schedule_exposed_ratio",
    "queue_wait_ratio", "contention_ratio", "offload_exposed_ratio",
    "hbm_gb_s", "h2d_gb_s", "d2h_gb_s", "cpu_utilization_ratio",
    "gemm_active_s", "attention_active_s", "moe_active_s",
    "all_reduce_active_s", "all_gather_active_s", "all_to_all_active_s",
}
STAGES = ("gen", "update_actor", "old_log_prob", "ref", "reward", "critic_values", "critic",
          "weight_sync", "adv", "checkpoint", "data_transfer", "other")
SCHEDULER = ("scheduler_ticks", "scheduled_sequences_mean", "running_requests_mean",
             "sequence_slot_occupancy", "completed_decode_requests")


def collect(result: dict, profiler: dict | None = None) -> RuntimeObservation:
    metrics = {}

    def add(name, value, source, basis):
        if value is not None:
            metrics[name] = Metric(value, source, basis)

    if result.get("status") == "ok":
        add("step_seconds", result.get("step_seconds"), "training_log", "scored_steps")
        for stage in STAGES:
            add(f"stage.{stage}.seconds", result.get("phases", {}).get(stage),
                result.get("phase_sources", {}).get(stage, "training_log"), "scored_steps")
    add("peak_hbm_gib", result.get("hbm_gib"), "device_sensor", "trial_peak_or_sampled_lower_bound")
    for stage, value in result.get("stage_hbm_gib", {}).items():
        add(f"stage.{stage}.hbm_gib", value, "stage_memory", "attributed_sensor_window")
    scheduler = result.get("rollout_scheduler", {})
    for name in SCHEDULER:
        add(f"rollout.{name}", scheduler.get(name), "vllm_scheduler", "instrumented_trial")
    for name in ("samples", "batches_mean", "batches_max", "sequences_mean", "prepare_seconds_mean"):
        add(f"actor_microbatch.{name}", result.get("actor_microbatch", {}).get(name),
            "verl_prepare_micro_batches", "actor_worker_calls")
    percentiles = (("0.5", "p50"), ("0.95", "p95"), ("0.99", "p99"))
    for quantile, name in percentiles:
        add(f"rollout.{name}_upper_s", scheduler.get("decode_seconds_bin_upper", {}).get(quantile),
            "vllm_scheduler_histogram", "completed_request_bin_upper_bound")

    for name, value in (profiler or {}).items():
        if name not in PROFILE_METRICS:
            raise ValueError(f"Unknown normalized profiler metric: {name}")
        metric = Metric(**value)
        if name.endswith("_ratio") and metric.value > 1:
            raise ValueError(f"Profiler ratio must be in [0,1]: {name}")
        metrics[name] = metric
    expected = PROFILE_METRICS | {f"stage.{s}.seconds" for s in STAGES} | {
        "peak_hbm_gib", "step_seconds", *(f"rollout.{name}_upper_s" for _, name in percentiles)}
    return RuntimeObservation(metrics, tuple(sorted(expected - metrics.keys())))
