from .metrics import eligible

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
