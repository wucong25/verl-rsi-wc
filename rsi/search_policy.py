"""Auditable, feedback-driven configuration search; no training-code mutation.

Policy observations contain measured outcomes, never the unqueried benchmark
table. Cross-task memories are soft priors, not portable feasibility certificates.
"""

import hashlib
import json
import math
import random
from pathlib import Path


def key(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(key(value).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def compatibility(source, target):
    """Versioned workload/hardware descriptors; unknown identity is not a match."""
    if source == target:
        return 1.0, "same-task reuse"
    required = ("algorithm", "precision", "backend")
    if any(not source.get(k) or source.get(k) != target.get(k) for k in required):
        return 0.0, "incompatible semantics/backend"
    weight = .15
    for field in ("model", "hardware", "cards", "sequence", "batch"):
        if source.get(field) is not None and source.get(field) == target.get(field):
            weight += .1
    return weight, "cross-task soft prior; remeasurement required"


def eligible(row, baseline, capacity):
    if row.get("status") != "ok":
        return False
    fields = ("throughput", "tokens", "reward", "hbm_gib")
    if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k]) for k in fields):
        return False
    return (row["throughput"] > 0 and row["hbm_gib"] <= capacity
            and abs(row["tokens"] / baseline["tokens"] - 1) <= .05
            and row["reward"] >= baseline["reward"] - .03)


def bottleneck(row):
    phases = row.get("phases", {})
    valid = {k: v for k, v in phases.items() if isinstance(v, (int, float)) and v >= 0}
    return max(valid, key=valid.get) if valid else "unknown"


class Policy:
    """Kernel regression with uncertainty exploration and learned OOM penalty.

    Unlike a fixed mutation order, scores and incumbent neighborhoods change
    after every observation. The JSON ranking records every score component.
    """

    def __init__(self, mode, candidates, baseline_config, task, seed, memories=()):
        if mode not in ("random", "fixed", "rsi", "rsi-memory"):
            raise ValueError(mode)
        if len({key(c) for c in candidates}) != len(candidates):
            raise ValueError("duplicate candidates")
        self.mode, self.candidates, self.base, self.task = mode, candidates, baseline_config, task
        self.rng = random.Random(seed)
        self.observed = []
        self.memories = list(memories) if mode == "rsi-memory" else []

    def observe(self, config, result):
        self.observed.append({"task": self.task, "config": config, "result": result})

    def propose(self, baseline):
        seen = {key(r["config"]) for r in self.observed}
        remaining = [c for c in self.candidates if key(c) not in seen]
        if not remaining:
            return None, []
        if self.mode == "random":
            return self.rng.choice(remaining), [{"reason": "uniform without replacement"}]
        if self.mode == "fixed":
            return remaining[0], [{"reason": "precommitted candidate order; no feedback"}]
        memories = []
        for row in self.memories + self.observed:
            weight, reason = compatibility(row["task"], self.task)
            # Invalid config, infrastructure failure, timeout != OOM evidence.
            if weight and row["result"].get("status") in ("ok", "oom"):
                memories.append((row, weight, reason))
        ranking = []
        for config in remaining:
            support = total = risk = 0.0
            evidence = []
            for row, transfer, reason in memories:
                distance = sum(config.get(k) != row["config"].get(k)
                               for k in config.keys() | row["config"].keys())
                weight = transfer * math.exp(-1.3 * distance)
                outcome = row["result"]
                if outcome["status"] == "oom":
                    risk += weight
                else:
                    gain = outcome.get("gain", 0.0)
                    total += weight * max(-.25, min(.25, gain))
                support += weight
                if weight > .05:
                    evidence.append({"distance": distance, "weight": weight, "kind": reason,
                                     "status": outcome["status"], "source": row.get("source")})
            predicted = total / (support + .2)
            oom_penalty = .12 * risk / (support + .2)
            exploration = .015 / math.sqrt(1 + support)
            # A small, declared phase prior, identical for cold and warm RSI.
            phase = bottleneck(self.observed[-1]["result"] if self.observed else baseline)
            changes = [k for k in config if config[k] != self.base.get(k)]
            phase_bonus = .002 * sum((phase == "gen" and ".rollout." in k)
                                    or (phase == "update_actor" and ".actor." in k and "recompute" in k)
                                    for k in changes)
            score = predicted - oom_penalty + exploration + phase_bonus
            ranking.append({"config": config, "score": score, "predicted_gain": predicted,
                            "oom_penalty": oom_penalty, "exploration": exploration,
                            "phase": phase, "phase_bonus": phase_bonus, "evidence": evidence})
        # Stable seeded tie breaking avoids candidate-order favoritism.
        self.rng.shuffle(ranking)
        ranking.sort(key=lambda r: r["score"], reverse=True)
        return ranking[0]["config"], ranking


def summarize(rows, baseline, capacity, cards, min_gain=.03):
    valid = [r for r in rows if eligible(r["result"], baseline, capacity)]
    best = max([baseline["throughput"]] + [r["result"]["throughput"] for r in valid])
    first = next((i + 1 for i, r in enumerate(rows)
                  if eligible(r["result"], baseline, capacity)
                  and r["result"]["throughput"] >= baseline["throughput"] * (1 + min_gain)), None)
    return {"trials": len(rows), "best_throughput": best, "best_gain": best / baseline["throughput"] - 1,
            "first_effective_trial": first,
            "oom_fraction": sum(r["result"]["status"] == "oom" for r in rows) / len(rows) if rows else 0,
            "device_seconds": sum(r["result"]["elapsed_seconds"] for r in rows) * cards,
            "statuses": {s: sum(r["result"]["status"] == s for r in rows)
                         for s in sorted({r["result"]["status"] for r in rows})}}
