"""Prequential metrics. Elapsed time includes failures and diagnostic probes."""
import statistics
from collections import defaultdict
from itertools import combinations
import math
import random



def ranks(values):
    positions = defaultdict(list)
    for i, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        positions[values[index]].append(i)
    return [statistics.mean(positions[v]) for v in values]


def ordering(pairs, k=3):
    """Lower is better. Do not break ties at the top-k boundary arbitrarily."""
    rho = recall = None
    if len(pairs) >= 3:
        x, y = map(ranks, zip(*pairs))
        if len(set(x)) > 1 and len(set(y)) > 1:
            rho = statistics.correlation(x, y)
            if len(x) > k and all(sorted(v)[k-1] < sorted(v)[k] for v in (x, y)):
                recall = sum(a < k and b < k for a, b in zip(x, y)) / k
    concordant = discordant = ties_prediction = ties_observation = 0
    for (x1, y1), (x2, y2) in combinations(pairs, 2):
        prediction, observation = x1 - x2, y1 - y2
        if prediction == observation == 0:
            continue
        if prediction == 0:
            ties_prediction += 1
        elif observation == 0:
            ties_observation += 1
        elif (prediction > 0) == (observation > 0):
            concordant += 1
        else:
            discordant += 1
    comparable = concordant + discordant
    denominator = math.sqrt((comparable + ties_prediction) * (comparable + ties_observation))
    comparable_observations = comparable + ties_prediction
    return {"pairs": len(pairs), "spearman": rho, "k": k, "top_k_recall": recall,
            "kendall_tau_b": (concordant-discordant)/denominator if denominator else None,
            "pairwise_accuracy": (concordant+.5*ties_prediction)/comparable_observations
            if comparable_observations else None, "pairwise_comparisons": comparable_observations}


def memory_metrics(rows):
    under = [max(0., actual - estimate) for actual, estimate, _ in rows]
    excess = [max(0., actual - bound) for actual, _, bound in rows if bound is not None]
    headroom = [bound-actual for actual, _, bound in rows if bound is not None]
    return {"n": len(rows), "mean_under_gib": statistics.mean(under) if under else None,
            "max_under_gib": max(under, default=None), "bounds": len(excess),
            "violation_rate": sum(x > 0 for x in excess)/len(excess) if excess else None,
            "max_excess_gib": max(excess, default=None),
            "mean_signed_headroom_gib": statistics.mean(headroom) if headroom else None}


def compare_curves(curves):
    """Right-continuous best gain, truncated at the shortest observed run."""
    if not curves or any(not points for points in curves.values()):
        raise ValueError("Empty search curve")
    horizon = min(points[-1]["seconds"] for points in curves.values())
    if not horizon > 0:
        raise ValueError("No common positive horizon")
    scores = {}
    for name, points in curves.items():
        area = last = best = 0.
        hits = {str(k): None for k in (3, 5, 7, 10)}
        for point in points:
            end = point["seconds"]
            if end < last or point["gain"] < best:
                raise ValueError("Expected cumulative time and best gain")
            if end > horizon:
                break
            area += (end-last)*best
            best, last = point["gain"], end
            for t in hits:
                if hits[t] is None and best + 1e-12 >= int(t)/100:
                    hits[t] = end
        area += (horizon-last)*best
        scores[name] = dict(gain=best, time_weighted_gain=area/horizon, gain_auc_seconds=area,
                            time_to_percent_s=hits)
    return dict(common_seconds=horizon, scores=scores)


def paired_interval(differences, seed=17, resamples=10000):
    """Paired seed-level percentile bootstrap, not a trial-level bootstrap."""
    if len(differences) < 2:
        raise ValueError("At least two independent paired seeds required")
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(resamples))
    low, high = means[int(.025*resamples)], means[min(resamples-1, int(.975*resamples))]
    return {"pairs": len(differences), "mean": statistics.mean(differences),
            "ci95": [low, high], "resamples": resamples, "seed": seed,
            "small_sample_exploratory": len(differences) < 5,
            "positive_lower_bound": low > 0}
