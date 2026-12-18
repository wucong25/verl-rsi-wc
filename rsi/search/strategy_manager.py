"""Discrete TPE and cost-aware strategy selection over a safety-filtered pool."""
import math
import random
from collections import Counter, defaultdict
from statistics import median

from rsi.core.identity import key


ARMS = ("adaptive_random", "adaptive_local", "adaptive_tpe", "adaptive_physics", "adaptive_bayesian")
ORDERED_AXES = {"kv_utilization", "max_seqs", "micro_tokens", "prefill_tokens"}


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


def local_measurements(local, samples, profile, best_rate):
    """Compare within identical configurations on either side of one ordered axis."""
    def background(shape, axis):
        return key({name: value for name, value in shape.items() if name != axis})

    curves = defaultdict(list)
    for shape, rate in samples:
        for axis in ORDERED_AXES.intersection(shape):
            curves[axis, background(shape, axis)].append((shape[axis], rate))
    evidence = {}
    for row in local:
        fields = row["mutation_fields"]
        if len(fields) != 1 or fields[0] not in ORDERED_AXES:
            continue
        axis = fields[0]
        shape = profile(row["config"])
        value = shape[axis]
        siblings = curves[axis, background(shape, axis)]
        lower = max((point for point in siblings if point[0] < value), default=None)
        upper = min((point for point in siblings if point[0] > value), default=None)
        neighbors = [point for point in (lower, upper) if point is not None]
        if not neighbors:
            continue
        nearest = min(neighbors, key=lambda point: abs(point[0]-value))
        proxy = nearest[1]
        if lower and upper:
            fraction = (value-lower[0])/(upper[0]-lower[0])
            proxy = lower[1] + fraction*(upper[1]-lower[1])
        evidence[key(shape)] = {
            "axis": axis, "neighbors": neighbors, "rate_proxy": proxy,
            "weak_bracket": len(neighbors) == 2 and max(rate for _, rate in neighbors) < .995*best_rate,
            "relative_distance": abs(nearest[0]-value)/max(abs(nearest[0]), 1e-9),
        }
    return evidence


def choose(ranking, history, completed, axes, profile, qualified, baseline_rate, trusted, seed,
           fixed_tpe=False, comparable=None, bayesian=False):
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
        rate = (result["throughput"] if qualified(result)
                and (comparable is None or comparable(result)) else 0.)
        if arm in ARMS:
            count, gain, seconds = evidence.get(arm, (0, 0., 0.))
            evidence[arm] = (count+1, gain+max(0., rate-best)/baseline_rate,
                             seconds+max(1., result["elapsed_seconds"]))
        best = max(best, rate)

    local = [row for row in pool if row.get("mutation_fields")
             and (not axes or set(row["mutation_fields"]).intersection(axes))]
    choices = {"adaptive_random": rng.choice(pool)}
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
    groups = {}
    matched = {}
    feasibility_groups = defaultdict(list)
    for row in history:
        result = row["result"]
        ordinary = not result.get("measurement_only") and not result.get("gain_audit")
        if ordinary and bayesian and comparable is not None and comparable(result):
            shape = profile(row["config"])
            feasibility_groups[key(shape)].append((shape, qualified(result)))
        if ordinary and qualified(result):
            shape = profile(row["config"])
            identity = key(shape)
            groups.setdefault(identity, (shape, []))[1].append(result["throughput"])
            if comparable is not None and comparable(result):
                matched.setdefault(identity, (shape, []))[1].append(result["throughput"])
    samples = sorted(((shape, median(rates)) for shape, rates in groups.values()), key=lambda pair: -pair[1])
    matched_samples = [(shape, median(rates)) for shape, rates in matched.values()]
    measured = {}
    if local and not fixed_tpe and not trusted and comparable is not None:
        measured_best = max((rate for _, rate in matched_samples), default=baseline_rate)
        measured = local_measurements(local, matched_samples, profile, max(baseline_rate, measured_best))
        shuffled = local.copy()
        rng.shuffle(shuffled)

        def local_rank(row):
            entry = measured.get(key(profile(row["config"])))
            if entry is None:
                return (True, 0., 0., 0.)
            if entry["axis"] == "kv_utilization" and len(entry["neighbors"]) == 1:
                # With no measured slope, probe the lower-memory end first.
                # This also separates the settings enough to expose a signal.
                upper = row.get("prediction", {}).get("upper_peak_gib", math.inf)
                return (not entry["weak_bracket"], entry["rate_proxy"], -upper,
                        -profile(row["config"])["kv_utilization"])
            return (not entry["weak_bracket"], entry["rate_proxy"], 0., -entry["relative_distance"])

        choices["adaptive_local"] = max(shuffled, key=local_rank)
    elif local:
        choices["adaptive_local"] = max(local, key=lambda row: (
            (row.get("measured_contrast") or {}).get("gain_per_second", 0.),
            row.get("anchor_measured_rate") or 0., -row["predicted_seconds"]))
    if not fixed_tpe and not trusted and comparable is not None:
        samples = sorted(matched_samples, key=lambda pair: -pair[1])
    if len(samples) >= 8 and axes and samples[0][1] > samples[-1][1]:
        cut = max(2, len(samples)//4)
        good = [shape for shape, _ in samples[:cut]]
        poor = [shape for shape, _ in samples[cut:]]
        tpe_pool = list(local or pool)
        if not fixed_tpe and not trusted and comparable is not None:
            rng.shuffle(tpe_pool)
        choices["adaptive_tpe"] = max(tpe_pool, key=lambda row: (
            tpe_score(profile(row["config"]), good, poor, axes),
            -row["predicted_seconds"] if fixed_tpe or trusted or comparable is None else 0.))

    posterior_scores = {}
    posterior_validation = None
    if bayesian and comparable is not None and len(matched_samples) >= 4 and not fixed_tpe:
        from .bayesian import GainPosterior, feasibility, validate_prefix
        # Include every varying execution axis, not only the diagnosed axis.
        shapes = [shape for shape, _ in matched_samples] + [profile(row["config"]) for row in pool]
        varying = sorted(axis for axis in shapes[0] if len({key(shape.get(axis)) for shape in shapes}) > 1)
        model = GainPosterior(matched_samples, baseline_rate, varying)
        posterior_validation = validate_prefix([(shape, rates[0]) for shape, rates in matched.values()],
                                               baseline_rate, varying)
        feasibility_samples = [(rows[0][0], sum(passed for _, passed in rows)/len(rows))
                               for rows in feasibility_groups.values()]
        for row in pool:
            shape = profile(row["config"])
            median_rate, sigma = model.predict(shape)
            acquisition = expected_gain_per_second(median_rate, best, sigma,
                                                   row["predicted_seconds"], row.get("risk_heuristic", 0.))
            constraint_weight = feasibility(shape, feasibility_samples, varying)
            # Untrusted ordering uses posterior information value rather than
            # treating an unvalidated surrogate mean as an actual gain.
            score = constraint_weight*(acquisition if posterior_validation["trusted"] else
                                       sigma*(1-row.get("risk_heuristic", 0.))/row["predicted_seconds"])
            posterior_scores[key(shape)] = {"median_rate": median_rate, "sigma_log_rate": sigma,
                                            "expected_gain_per_second": acquisition,
                                            "feasibility_weight": constraint_weight, "score": score}
        choices["adaptive_bayesian"] = max(pool, key=lambda row: posterior_scores[key(profile(row["config"]))]["score"])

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
                                "physics_expected_gain_per_second": physics_scores,
                                "matched_distinct_configs": len(matched_samples),
                                "local_measured_evidence": measured,
                                "bayesian_acquisition": posterior_scores,
                                "bayesian_validation": posterior_validation}
