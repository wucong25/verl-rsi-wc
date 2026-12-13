"""Prequential metrics. Elapsed time includes failures and diagnostic probes."""
import statistics
from collections import defaultdict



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
    return {"pairs": len(pairs), "spearman": rho, "k": k, "top_k_recall": recall}


def memory_metrics(rows):
    under = [max(0., actual - estimate) for actual, estimate, _ in rows]
    excess = [max(0., actual - bound) for actual, _, bound in rows if bound is not None]
    return {"n": len(rows), "mean_under_gib": statistics.mean(under) if under else None,
            "max_under_gib": max(under, default=None), "bounds": len(excess),
            "violation_rate": sum(x > 0 for x in excess)/len(excess) if excess else None,
            "max_excess_gib": max(excess, default=None)}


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
        hits = {str(k): None for k in (3, 5, 7)}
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
