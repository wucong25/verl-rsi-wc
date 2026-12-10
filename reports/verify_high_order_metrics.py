"""Read-only independent raw-metric/config verification of the v3 live campaign.

Run from the project root: python reports/verify_high_order_metrics.py CAMPAIGN
Requires the training environment's PyYAML. Does not launch training.
"""

import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.qwen35_search import BASE, audit_config
from rsi.search_policy import eligible


def close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Metric mismatch: {actual} vs {expected}")


def verify(root):
    import yaml
    protocol = json.loads((root / "protocol.json").read_text())
    completion = json.loads((root / "complete.json").read_text())
    if not all(completion.get(k) is True for k in ("complete", "source_unchanged", "search_unchanged", "launcher_unchanged")):
        raise ValueError("Not a complete, integrity-checked campaign")
    baseline = json.loads((root / "reference.json").read_text())
    base_config = yaml.safe_load((root / "baseline/resolved.yaml").read_text())
    targets = [(root / "baseline", BASE, baseline)]
    costs = {}
    for mode in ("random", "high_order"):
        observations = sorted((root / mode).glob("trial-*/observation.json"))
        if len(observations) != protocol["trials"]:
            raise ValueError("Missing candidate observations")
        costs[mode] = 0.
        for path in observations:
            row = json.loads(path.read_text())
            elapsed = row["result"]["elapsed_seconds"]
            if not math.isfinite(elapsed) or elapsed <= 0:
                raise ValueError("Invalid candidate cost")
            costs[mode] += elapsed
            targets.append((path.parent, row["config"], row["result"]))
        close(costs[mode], completion["candidate_seconds"][mode])
    close(baseline["elapsed_seconds"], completion["baseline_seconds"])
    close(completion["per_policy_seconds_cap"],
          max(0., (protocol["total_seconds"] - baseline["elapsed_seconds"])/2))
    checked = []
    for directory, config, result in targets:
        resolved = yaml.safe_load((directory / "resolved.yaml").read_text())
        changes = audit_config(base_config, resolved, config)
        if result["status"] == "ok":
            rows = {}
            for line in (directory / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                if "perf/total_num_tokens" in row["data"]:
                    rows[int(row["step"])] = row["data"]
            if set(rows) != {1, 2, 3, 4}:
                raise ValueError("Incomplete raw steps")
            tokens = sum(rows[i]["perf/total_num_tokens"] for i in (2, 3))
            seconds = sum(rows[i]["perf/time_per_step"] for i in (2, 3))
            close(result["tokens"], tokens)
            close(result["throughput"], tokens / seconds / 16)
            close(result["reward"], statistics.mean(rows[i]["critic/score/mean"] for i in (2, 3)))
            for phase in ("gen", "update_actor", "old_log_prob", "ref"):
                close(result["phases"][phase], statistics.mean(rows[i]["timing_s/" + phase] for i in (2, 3)))
            memory = json.loads((directory / "memory-summary.json").read_text())
            if memory.get("error") or memory["samples"] < 2 or set(memory["peak_gib_per_device"]) != {str(i) for i in range(16)}:
                raise ValueError("Incomplete physical memory evidence")
            close(result["hbm_gib"], max(memory["peak_gib_per_device"].values()))
            if "gain" in result:
                expected = result["throughput"]/baseline["throughput"] - 1 if eligible(result, baseline, 64) else -.25
                close(result["gain"], expected)
        elif result["status"] == "oom":
            log = (directory / "run.log").read_text(errors="replace").lower()
            if not any(marker in log for marker in ("out of memory", "207001")):
                raise ValueError("OOM record lacks log evidence")
        checked.append({"directory": str(directory.relative_to(root)), "status": result["status"],
                        "config_changes_checked": len(changes)})
    return {"verified": True, "measurements": checked, "candidate_seconds": costs,
            "baseline_seconds": baseline["elapsed_seconds"],
            "total_accounted_seconds": baseline["elapsed_seconds"] + sum(costs.values()),
            "note": "Raw metrics, HBM and resolved configs checked; throughput superiority is a separate empirical conclusion."}


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
