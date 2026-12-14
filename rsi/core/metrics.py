import math

def eligible(row, baseline, capacity, *, require_reward=True):
    if row.get("status") != "ok":
        return False
    fields = ("throughput", "tokens", "hbm_gib")
    if require_reward:
        fields += ("reward",)
    if any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k]) for k in fields):
        return False
    return (row["throughput"] > 0 and 0 <= row["hbm_gib"] <= capacity
            and baseline["tokens"] > 0 and row["tokens"] > 0
            and abs(row["tokens"] / baseline["tokens"] - 1) <= .05
            and (not require_reward or row["reward"] >= baseline["reward"] - .03))
