import math

def eligible(row, baseline, capacity):
    if row.get("status") != "ok":
        return False
    fields = ("throughput", "tokens", "reward", "hbm_gib")
    if any(not isinstance(row.get(k), (int, float)) or not math.isfinite(row[k]) for k in fields):
        return False
    return (row["throughput"] > 0 and row["hbm_gib"] <= capacity
            and abs(row["tokens"] / baseline["tokens"] - 1) <= .05
            and row["reward"] >= baseline["reward"] - .03)
