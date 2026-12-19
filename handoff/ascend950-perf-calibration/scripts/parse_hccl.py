"""Parse hccl-probe.log per-rank JSON lines into hccl-950.json for update_context.py."""
import json
import os
import re
import statistics

rows = []
for line in open(os.environ.get("HCCL_LOG", "/mnt/share/w00889319/hccl-probe.log"), errors="replace"):
    line = line.strip()
    if line.startswith("{") and "allreduce_algorithm_gb_s" in line:
        rows.append(json.loads(line))

assert rows, "no rank rows found"
rank0 = next(r for r in rows if r["local_rank"] == 0)
samples = rank0["samples"]
out = {"all_reduce": {}}
for s in samples:
    out["all_reduce"][str(s["mib"] * 2**20)] = {
        "payload_bytes": s["mib"] * 2**20,
        "algorithm_gb_s": s["allreduce_algorithm_gb_s"],
        "bus_gb_s": s.get("allreduce_bus_gb_s"),
        "latency_us": 10,
    }
# fallback: small-message (4 MiB) rate, conservative for latency-dominated payloads
small = samples[0]
out["fallback"] = {"algorithm_gb_s": small["allreduce_algorithm_gb_s"], "latency_us": 10}
out["world_size"] = rank0["world_size"]
out["per_rank_spread"] = {
    str(s["mib"]): round(statistics.pstdev([r["samples"][i]["allreduce_algorithm_gb_s"] for r in rows]), 2)
    for i, s in enumerate(samples)
}
json.dump(out, open(os.environ.get("HCCL_OUT", "/mnt/share/w00889319/hccl-950.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
print("ranks parsed:", len(rows))
