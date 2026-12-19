"""Use the frozen target's exact steps and source metric names."""
import json
import math
import statistics
from pathlib import Path


PHASE_FIELDS = {"gen": "gen", "update_actor": "update_actor", "old_log_prob": "old_log_prob", "ref": "ref",
                "weight_sync": "update_weights", "adv": "adv", "reward": "reward",
                "critic_values": "values", "critic": "update_critic",
                "checkpoint": "save_checkpoint", "data_transfer": "data_transfer"}
QUALITY_FIELDS = ("actor/ppo_kl", "actor/kl_loss", "rollout_corr/kl", "rollout_corr/k3_kl")


def read_trial_steps(directory):
    rows = {}
    for line in (Path(directory)/"metrics.jsonl").read_text().splitlines():
        event = json.loads(line)
        if "perf/total_num_tokens" in event["data"]:
            rows[int(event["step"])] = event["data"]
    if set(rows) != {1, 2, 3, 4}:
        raise ValueError(f"Incomplete four-step measurement: {sorted(rows)}")
    return rows


def read_steps(directory):
    rows = read_trial_steps(directory)
    return [rows[2], rows[3]]


def scored_metrics(steady):
    def values(field):
        labels = [r.get(field) for r in steady]
        return labels if all(type(v) in (float, int) and math.isfinite(v) for v in labels) else None

    phases, sources = {}, {}
    for phase, name in PHASE_FIELDS.items():
        field = "timing_s/" + name
        labels = values(field)
        if labels is None and phase in ("weight_sync", "critic", "checkpoint"):
            # Older trainer log exports have the canonical names.
            field = "timing_s/" + phase
            labels = values(field)
        if labels and min(labels) >= 0:
            phases[phase] = statistics.mean(labels)
            sources[phase] = field
    for required in ("gen", "update_actor", "old_log_prob", "ref"):
        if required not in phases:
            raise ValueError(f"Missing scored phase {required}")
    quality = {}
    for field in QUALITY_FIELDS:
        labels = values(field)
        if labels:
            quality[field] = {"mean": statistics.mean(labels), "max": max(labels), "steps": len(labels)}
    return {"phases": phases, "phase_sources": sources, "quality_metrics": quality}
