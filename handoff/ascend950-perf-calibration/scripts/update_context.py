"""Merge measured probe-950.json into physics context hardware section, re-run predictions."""
import json
import os
import math
import statistics
import sys

sys.path.insert(0, os.environ.get("RSI_ROOT", "/mnt/share/w00889319/verl-rsi-wc"))
from rsi.analyze.inputs import load_document
from rsi.analyze.physics import predict
from rsi.knowledge.feedback import FeedbackModel
from rsi.analyze.inputs import task_id

ctx = json.load(open(os.environ.get("CTX", "/mnt/share/w00889319/physics-950.json")))
probe = json.load(open(os.environ.get("PROBE", "/mnt/share/w00889319/probe-950.json")))
hccl = json.load(open(os.environ.get("HCCL", "/mnt/share/w00889319/hccl-950.json")))  # {"all_reduce": {group: {"algorithm_gb_s":..,"latency_us":..}}, ...}

h = ctx["hardware"]
h["gemm_samples"] = [{"shape": s["shape"], "tflops": s["tflops"]} for s in probe["gemm_samples"]]
h["hbm_gb_s"] = probe["hbm_gb_s"]
h["h2d_gb_s"] = probe["h2d_gb_s"]
h["d2h_gb_s"] = probe["d2h_gb_s"]
# scalar compute prior: use the physics-shape sample so effective_compute has a fallback
h["compute_tflops"] = probe["gemm_samples"][0]["tflops"]
h["collectives"] = [
    {"operation": op, "group": hccl["world_size"], "payload_bytes": v["payload_bytes"],
     "algorithm_gb_s": v["algorithm_gb_s"], "latency_us": v["latency_us"]}
    for op, groups in hccl.items() if isinstance(groups, dict) and all(isinstance(v, dict) for v in groups.values())
    for g, v in groups.items()
]
h["collective_fallback"] = hccl["fallback"]
h["provenance"] = {"probe": "rsi.plugins.hardware.probe npu:0 + rsi.bandwidth 8-rank HCCL, rack16os2 950DT",
                   "probe_device": probe["device_name"]}
h["assumptions"] = ["GEMM/H2D/D2H/HBM/collectives measured by microprobe; rates are synthetic, not workload MFU"]

out_path = os.environ.get("CTX_OUT", "/mnt/share/w00889319/physics-950-measured.json")
json.dump(ctx, open(out_path, "w"), indent=1)
print("context updated:", out_path)
print("hardware:", json.dumps({k: v for k, v in h.items() if k != "gemm_samples"}, indent=1)[:800])
for s in probe["gemm_samples"]:
    print(f"  gemm {s['shape']}: {s['tflops']:.1f} TFLOPS")

CANDIDATES = {
    "baseline": {},
    "g001-01": {"tp": 1, "pp": 2, "ep": 4, "ref_tp": 1, "ref_pp": 2, "ref_ep": 4},
    "g001-02": {"rollout_tp": 8},
    "g002-01": {"tp": 2, "pp": 4, "ep": 2, "ref_tp": 2, "ref_pp": 4, "ref_ep": 2, "rollout_tp": 8},
    "g002-02": {"tp": 4, "pp": 2, "ep": 4, "ref_tp": 4, "ref_pp": 2, "ref_ep": 4, "rollout_tp": 8},
}
MEASURED_STEP = {"baseline": 29.90, "g001-01": 30.82, "g001-02": 28.69, "g002-01": 29.05, "g002-02": 29.65}

print(f"\n{'config':<10} {'pred_step':>9} {'measured':>8} {'err':>7} | gen olp ref upd wsync other")
for name, cand in CANDIDATES.items():
    r = predict(ctx, cand)
    p = r["phases"]
    m = MEASURED_STEP[name]
    err = abs(math.log(r["step_seconds"] / m))
    print(f"{name:<10} {r['step_seconds']:>9.2f} {m:>8.2f} {err:>7.1%} | "
          f"{p['gen']['seconds']:5.2f} {p['old_log_prob']['seconds']:4.2f} {p['ref']['seconds']:4.2f} "
          f"{p['update_actor']['seconds']:5.2f} {p['weight_sync']['seconds']:4.2f} {p['other']['seconds']:5.2f}")
    warn = [w for w in r["warnings"] if "extrapolat" in w or "unmeasured" in w.lower()]
    if warn:
        print("   warnings:", warn)
