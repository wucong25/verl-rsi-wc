"""Versioned feasibility-first, interaction-aware and cost-aware search.

No external optimizer dependency. Boundaries are conservative Qwen adapter
assumptions, not portable hardware capacity certificates.
"""

import itertools
import math
import re

from .search_policy import Policy, compatibility, key

VERSION = "feasibility-interactions-cost-v2"
SETTINGS = {"ridge": .1, "epsilon": .2, "optimism": .02, "risk_weight": .12}
PREFIX = "actor_rollout_ref."


def dimensions(config):
    """Treat recomputation method/layers as one categorical decision."""
    return (
        config[PREFIX + "actor.megatron.param_offload"],
        config[PREFIX + "rollout.gpu_memory_utilization"],
        (config[PREFIX + "actor.megatron.override_transformer_config.recompute_method"],
         config[PREFIX + "actor.megatron.override_transformer_config.recompute_num_layers"]),
        config[PREFIX + "rollout.tensor_model_parallel_size"],
    )


def features(config):
    values = dimensions(config)
    # One-hot main effects plus all six pairwise categorical interactions.
    result = {("bias",)}
    result.update(("main", i, key(v)) for i, v in enumerate(values))
    result.update(("pair", i, key(values[i]), j, key(values[j]))
                  for i, j in itertools.combinations(range(4), 2))
    return result


def kernel(left, right):
    return len(left & right) / math.sqrt(len(left) * len(right))


def solve(matrix, values):
    """Small dense SPD ridge system, Gaussian elimination with pivoting."""
    rows = [list(row) + [value] for row, value in zip(matrix, values)]
    for col in range(len(rows)):
        pivot = max(range(col, len(rows)), key=lambda i: abs(rows[i][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        if abs(scale) < 1e-12:
            raise ValueError("Singular ridge system")
        rows[col] = [v / scale for v in rows[col]]
        for i in range(len(rows)):
            if i != col:
                factor = rows[i][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[col])]
    return [row[-1] for row in rows]


def predict(config, records, field, default=0.0):
    usable = [(r, weight) for r, weight in records
              if isinstance(r["result"].get(field), (int, float))
              and math.isfinite(r["result"][field])]
    if not usable:
        return default, 1.0
    vectors = [features(r["config"]) for r, _ in usable]
    matrix = [[kernel(a, b) + (SETTINGS["ridge"] / usable[i][1] if i == j else 0)
               for j, b in enumerate(vectors)] for i, a in enumerate(vectors)]
    values = [r["result"][field] - default for r, _ in usable]
    target = features(config)
    cross = [kernel(target, vector) for vector in vectors]
    coefficients = solve(matrix, values)
    gain = default + sum(a * b for a, b in zip(cross, coefficients))
    variance = max(0.0, 1 - sum(a * b for a, b in zip(cross, solve(matrix, cross))))
    return gain, math.sqrt(variance)


def classify_oom(text):
    """Attribute only a device OOM with local traceback evidence; otherwise unknown.

    Distributed logs may interleave. Multiple inferred stages are ambiguous.
    Host OOM must never establish an HBM boundary.
    """
    device = re.compile(r"NPU out of memory|CUDA out of memory|ACL_ERROR_RT_MEMORY_ALLOCATION|\b207001\b", re.I)
    matches = list(device.finditer(text))
    if not matches:
        return {"oom_kind": "unknown", "oom_stage": "unknown", "oom_evidence": []}
    patterns = {
        "parameter_load": r"\bin (?:load_model|load_weights|load_checkpoint|init_model)\b",
        "rollout": r"\bin (?:generate_sequences|execute_model|initialize_kv_cache|_initialize_kv_caches)\b",
        "actor_update": r"\bin (?:update_actor|update_policy|train_batch|backward_step|optimizer_step)\b",
    }
    evidence = []
    stages = set()
    for match in matches:
        window = text[max(0, match.start() - 6000):match.start()]
        for stage, pattern in patterns.items():
            for hit in re.finditer(pattern, window):
                stages.add(stage)
                evidence.append({"stage": stage, "marker": hit.group(), "oom_offset": match.start()})
    return {"oom_kind": "device", "oom_stage": next(iter(stages)) if len(stages) == 1 else "unknown",
            "oom_evidence": evidence[-12:]}


def no_less_memory(candidate, failed, stage):
    """Same TP only; never infer ordering across TP or recompute methods."""
    off, kv, rec, tp = dimensions(candidate)
    old_off, old_kv, old_rec, old_tp = dimensions(failed)
    if tp != old_tp or (old_off is False and off is True):
        return False
    if stage == "parameter_load":
        return kv == old_kv and rec == old_rec
    if stage == "rollout":
        return kv >= old_kv and rec == old_rec
    if stage == "actor_update":
        recompute_ge = rec == old_rec or (rec[0] == old_rec[0] == "block" and rec[1] <= old_rec[1])
        return kv == old_kv and recompute_ge
    return candidate == failed


def boundaries(config, records):
    blocked, conflicts = [], []
    for row, _ in records:
        result = row["result"]
        if result.get("status") != "oom" or result.get("oom_kind") != "device":
            continue
        stage = result.get("oom_stage", "unknown")
        if not no_less_memory(config, row["config"], stage):
            continue
        evidence = {"stage": stage, "config": row["config"], "source": row.get("source"),
                    "evidence": result.get("oom_evidence", [])}
        # A successful run inside the inferred region falsifies the boundary.
        contradictory = any(r["result"].get("status") == "ok"
                            and no_less_memory(r["config"], row["config"], stage) for r, _ in records)
        (conflicts if contradictory else blocked).append(evidence)
    return blocked, conflicts


class PolicyV2(Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for config in self.candidates:
            dimensions(config)  # Reject unsupported adapters rather than silently mis-score.

    def propose(self, baseline):
        if self.mode in ("random", "fixed"):
            return super().propose(baseline)
        seen = {key(r["config"]) for r in self.observed}
        records = []
        for row in self.memories + self.observed:
            weight, _ = compatibility(row["task"], self.task)
            if weight:
                dimensions(row["config"])
                records.append((row, weight))
        # Baseline is fresh same-task feasibility and cost evidence, not a trial.
        fresh = {"task": self.task, "config": self.base, "result": baseline | {"gain": 0.0}, "source": "fresh baseline"}
        records.append((fresh, 1.0))
        same = [(r, w) for r, w in records if r["task"] == self.task]
        successes = [(r | {"result": r["result"] | {"gain": max(-.25, min(.25, r["result"].get("gain", 0)))}}, w)
                     for r, w in records if r["result"].get("status") == "ok"]
        # Costs include all outcomes, but only same-task wall times are portable here.
        costs = [(r | {"result": r["result"] | {"log_cost": math.log(r["result"]["elapsed_seconds"])}}, w)
                 for r, w in same if isinstance(r["result"].get("elapsed_seconds"), (int, float))
                 and math.isfinite(r["result"]["elapsed_seconds"]) and r["result"]["elapsed_seconds"] > 0]
        default_cost = max(1.0, baseline.get("elapsed_seconds", 1500))
        ranking = []
        for config in self.candidates:
            if key(config) in seen:
                continue
            blocked, conflicts = boundaries(config, same)
            gain, uncertainty = predict(config, successes, "gain")
            log_cost, _ = predict(config, costs, "log_cost", math.log(default_cost))
            seconds = math.exp(max(0.0, min(math.log(86400), log_cost)))
            risks = [(kernel(features(config), features(r["config"])) ** 4 * w, r["result"]["status"])
                     for r, w in records if r["result"].get("status") in ("ok", "oom")]
            risk = sum(w for w, status in risks if status == "oom") / (1 + sum(w for w, _ in risks))
            utility = gain + SETTINGS["optimism"] * uncertainty - SETTINGS["risk_weight"] * risk
            # Negative utility is multiplied by cost, so long bad trials cannot
            # improve their score merely by dividing a negative value by time.
            ratio = seconds / default_cost
            score = utility / ratio if utility >= 0 else utility * ratio
            ranking.append({"config": config, "score": score, "predicted_gain": gain,
                            "uncertainty": uncertainty, "risk": risk, "predicted_seconds": seconds,
                            "blocked": bool(blocked), "boundaries": blocked, "boundary_conflicts": conflicts,
                            "version": VERSION})
        self.rng.shuffle(ranking)
        ranking.sort(key=lambda r: (r["blocked"], -r["score"]))
        allowed = [r for r in ranking if not r["blocked"]]
        if not allowed:
            return None, ranking
        explore = self.rng.random() < SETTINGS["epsilon"]
        chosen = self.rng.choice(allowed) if explore else allowed[0]
        for row in ranking:
            row["selected"] = row is chosen
            row["selection_mode"] = "epsilon_random_feasible" if explore else "cost_aware"
        return chosen["config"], ranking
