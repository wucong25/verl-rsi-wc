"""Chronological calibration of a measured short-prefix speed proxy."""
import math
import statistics

from .search_metrics import ordering


def audit_proxy(rows, baseline_rate):
    """Only assess observed prefixes; never treat a partial run as a winner."""
    seen, offsets, pairs, constant = set(), [], [], []
    for row in rows:
        identity = row["identity"]
        if identity in seen:
            continue
        seen.add(identity)
        proxy, full = row["proxy_rate"], row["full_rate"]
        if offsets and len(offsets) >= 4:
            estimate = proxy*math.exp(statistics.median(offsets))
            pairs.append((estimate, full))
            constant.append(abs(baseline_rate/full-1))
        offsets.append(math.log(full/proxy))
    mape = statistics.mean(abs(a/b-1) for a,b in pairs) if pairs else None
    control = statistics.mean(constant) if constant else None
    rank = ordering(pairs)
    return {"distinct_full_configurations": len(seen), "prefix_validation_samples": len(pairs),
            "mape": mape, "constant_mape": control, "ordering": rank,
            "promotion_gate_passed": len(pairs) >= 4 and mape < .9*control
            and rank["pairwise_comparisons"] >= 5 and rank["pairwise_accuracy"] >= .7,
            "mode": "observed_full_run_prefix_replay", "realized_pilot_savings": None}
