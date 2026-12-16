"""Discrete TPE and cost-aware strategy selection over a safety-filtered pool."""
import math
import random
from collections import Counter

from rsi.core.identity import key


ARMS = ("adaptive_random", "adaptive_local", "adaptive_tpe", "adaptive_physics")


def expected_gain_per_second(projected_rate, best_rate, sigma, seconds, risk):
    """Expected positive relative gain under a log-normal rate projection."""
    median = projected_rate / best_rate
    sigma = min(.10, max(0., sigma))
    if sigma:
        z = math.log(median) / sigma
        mean = median * math.exp(sigma**2 / 2)
        gain = (mean * math.erfc(-(z+sigma)/math.sqrt(2))
                - math.erfc(-z/math.sqrt(2))) / 2
    else:
        gain = median - 1
    return max(0., gain) * (1-risk) / seconds


def tpe_score(profile, good, poor, axes):
    """Smoothed categorical density ratio. Fit to completed rows only."""
    score = 0.
    for axis in axes:
        yes, no = Counter(key(row.get(axis)) for row in good), Counter(key(row.get(axis)) for row in poor)
        size = len(yes.keys() | no.keys() | {key(profile.get(axis))})
        value = key(profile.get(axis))
        score += math.log((yes[value]+1)/(len(good)+size)) - math.log((no[value]+1)/(len(poor)+size))
    return score


def choose(ranking, history, completed, axes, profile, qualified, baseline_rate, trusted, seed, fixed_tpe=False):
    pool = sorted((row for row in ranking if not row["blocked"] and row["memory_safe_estimate"]
                   and (fixed_tpe or not row.get("gain_deferred"))), key=lambda row: key(profile(row["config"])))
    if not pool:
        return None, {}
    rng = random.Random(seed)
    evidence = {}
    best = baseline_rate
    for row in completed:
        result = row["result"]
        arm = result.get("evolution_mode")
        if result.get("measurement_only") or result.get("gain_audit"):
            continue
        rate = result["throughput"] if qualified(result) else 0.
        if arm in ARMS:
            count, gain, seconds = evidence.get(arm, (0, 0., 0.))
            evidence[arm] = (count+1, gain+max(0., rate-best)/baseline_rate,
                             seconds+max(1., result["elapsed_seconds"]))
        best = max(best, rate)

    local = [row for row in pool if row.get("mutation_fields")
             and (not axes or set(row["mutation_fields"]).intersection(axes))]
    choices = {"adaptive_random": rng.choice(pool)}
    if local:
        choices["adaptive_local"] = max(local, key=lambda row: (
            (row.get("measured_contrast") or {}).get("gain_per_second", 0.),
            row.get("anchor_measured_rate") or 0., -row["predicted_seconds"]))
    physics_scores = {}
    if trusted:
        for row in pool:
            identity = key(profile(row["config"]))
            physics_scores[identity] = expected_gain_per_second(
                row["projected_rate"], best, row["prediction"]["sigma_log_seconds"],
                row["predicted_seconds"], row["risk_heuristic"])
        choices["adaptive_physics"] = max(
            pool, key=lambda row: (physics_scores[key(profile(row["config"]))], row["projected_rate"]))
    # One median per effective configuration prevents confirmation repeats
    # from dominating the density fit.
    from statistics import median
    groups = {}
    for row in history:
        result = row["result"]
        if not result.get("measurement_only") and not result.get("gain_audit") and qualified(result):
            shape = profile(row["config"])
            groups.setdefault(key(shape), (shape, []))[1].append(result["throughput"])
    samples = sorted(((shape, median(rates)) for shape, rates in groups.values()), key=lambda pair: -pair[1])
    if len(samples) >= 8 and axes and samples[0][1] > samples[-1][1]:
        cut = max(2, len(samples)//4)
        good = [shape for shape, _ in samples[:cut]]
        poor = [shape for shape, _ in samples[cut:]]
        choices["adaptive_tpe"] = max(local or pool, key=lambda row: (
            tpe_score(profile(row["config"]), good, poor, axes), -row["predicted_seconds"]))

    total = sum(v[0] for v in evidence.values())
    indices = {}
    for arm in choices:
        count, gain, seconds = evidence.get(arm, (0, 0., 0.))
        # Absolute objective is improvement over the best measured result so
        # far. Startup, failed attempts and cleanup all consume budget.
        indices[arm] = (3600*gain/seconds + .02*math.sqrt(math.log1p(total)/count)) if count else None
    unexplored = [arm for arm in choices if indices[arm] is None]
    if fixed_tpe:
        arm = "adaptive_tpe" if "adaptive_tpe" in choices else "adaptive_random"
    else:
        arm = unexplored[0] if unexplored else max(indices, key=indices.get)
    return (arm, choices[arm]), {"indices": indices, "outcomes": evidence,
                                "tpe_distinct_configs": len(samples), "axes": list(axes),
                                "physics_expected_gain_per_second": physics_scores}
