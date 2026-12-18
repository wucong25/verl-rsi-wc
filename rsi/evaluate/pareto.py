"""Observed, quality-constrained Pareto front; no forecast is adopted here."""
from collections import defaultdict
import math
import statistics


OBJECTIVES = {"throughput": 1, "reward": 1, "hbm_gib": -1, "step_seconds": -1}


def frontier(rows):
    groups = defaultdict(list)
    for row in rows:
        result = row["result"]
        if all(type(result.get(name)) in (int, float) and math.isfinite(result[name]) for name in OBJECTIVES):
            groups[row["identity"]].append(result)
    points = []
    for identity, results in groups.items():
        point = {name: statistics.median(r[name] for r in results) for name in OBJECTIVES}
        point["hbm_gib"] = max(r["hbm_gib"] for r in results)
        points.append({"identity": identity, "measurements": len(results), **point})

    def dominates(a, b):
        differences = [(a[name]-b[name])*direction for name, direction in OBJECTIVES.items()]
        return min(differences) >= 0 and max(differences) > 0

    return {"objectives": OBJECTIVES, "complete_measurements": sum(map(len, groups.values())),
            "omitted_incomplete_measurements": len(rows)-sum(map(len, groups.values())),
            "points": [point for point in points if not any(dominates(other, point) for other in points)]}
