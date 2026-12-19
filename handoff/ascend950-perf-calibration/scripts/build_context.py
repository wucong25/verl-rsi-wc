"""Build physics context for Qwen3-30B-A3B on 8x Ascend 950 and predict all perf-950 configs.

Hardware rates are ASSUMED placeholders (provenance recorded) until the NPU
microprobe can run; model section is measured from safetensors headers;
workload means are measured from baseline metrics.jsonl.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.environ.get("RSI_ROOT", "/mnt/share/w00889319/verl-rsi-wc"))
from rsi.analyze.inputs import load_document, model_profile, tensor_inventory
from rsi.analyze.physics import predict

MODEL = Path(os.environ.get("MODEL", "/mnt/weight/Qwen3-30B-A3B"))

tensors, sources = tensor_inventory(MODEL)
model = model_profile(load_document(MODEL / "config.json"), tensors)
print("model:", model["name"], "layers", model["layers"], "experts", model["experts"],
      "stored_gib", round(model["stored_bytes"] / 2**30, 1),
      "dense/layer", model["layer_parameters"][0]["dense_parameters"],
      "expert/layer", model["layer_parameters"][0]["expert_parameters"],
      "tied", model["tied_embeddings"])

# Launch settings from rsi.plugins.targets.verl.launch (perf-950 run:
# --batch 8 --response 64 --micro 1, rollout.n=2, rollout_memory=0.36,
# enforce_eager, param_offload, cpu adam fraction 1.0, recompute uniform/1).
script = {
    "tp": 4, "pp": 1, "ep": 8, "etp": 1, "cp": 1,
    "sequence_parallel": False,
    "param_offload": True, "optimizer_offload": True, "distributed_optimizer": False,
    "recompute_method": "uniform", "recompute_layers": 1, "recompute_granularity": "full",
    "micro_batch": 1, "dynamic_batch": False, "micro_tokens": 144,
    "mini_batch": 8, "epochs": 1,
    "rollout_tp": 4, "rollout_pp": 1, "rollout_ep": 1,
    "kv_utilization": 0.36, "max_seqs": 256, "prefill_tokens": 8192,
    "free_cache": True, "enforce_eager": True,
    "cards": 8, "batch": 8, "rollout_n": 2,
    "prompt_tokens": 512, "response_tokens": 64,
    "weight_bytes": 2, "gradient_bytes": 4, "optimizer_bytes": 12,
    "ref_offload": True, "ref_tp": 4, "ref_pp": 1, "ref_ep": 8, "ref_etp": 1,
    "cpu_optimizer_fraction": 1.0,
}

hardware = {
    "cards": 8,
    "capacity_gib": 144.0,
    "compute_tflops": 800.0,
    "hbm_gb_s": 4000.0,
    "h2d_gb_s": 32.0,
    "d2h_gb_s": 32.0,
    "placement": "default",
    "collectives": [],
    "collective_fallback": {"algorithm_gb_s": 100.0, "latency_us": 10},
    "provenance": {"assumed": "no probe yet; NPU busy with another tenant"},
    "assumptions": [
        "compute_tflops=800, hbm_gb_s=4000, h2d/d2h=32 are ASSUMED placeholders pending rsi probe",
        "collective_fallback 100 GB/s + 10us latency is ASSUMED pending HCCL bandwidth probe",
        "capacity_gib=144 measured from npu-smi topology inventory",
    ],
}

# prompt/response means measured from baseline metrics.jsonl steps 1-4
runtime = {
    "prompt_mean": 83.7, "response_mean": 63.9,
    "activation_multiplier": 1, "decode_tail_factor": 1.1, "moe_imbalance": 1.1,
    "comm_overlap": 0.3, "transfer_overlap": 0.2,
    "rollout_weight_retention": 0, "rollout_cache_retention": 0,
    "selective_recompute_fraction": 0.1,
    "workspace_gib": 2, "allocator_reserve_gib": 1, "graph_gib": 1,
    "load_temporary_fraction": 0.2, "extra_resident_fraction": 1,
    "forward_buffers": 8, "logits_materialized_fraction": 0.1,
    "reshard_buffer_gib": 1, "optimizer_cpu_seconds": 0.1, "other_seconds": 10,
    "memory_uncertainty_gib": 3, "safety_margin_gib": 2,
    "trial_steps": 4, "startup_seconds": 600,
}

context = {"schema": 1, "model": model, "script": script, "hardware": hardware, "runtime": runtime,
           "provenance": {"model": "safetensors headers /mnt/weight/Qwen3-30B-A3B",
                          "workload": "perf-950 baseline metrics.jsonl steps 1-4",
                          "hardware": "ASSUMED placeholders, probe pending"}}
Path(os.environ.get("CTX_OUT", "/mnt/share/w00889319/physics-950.json")).write_text(json.dumps(context, indent=1))

# launch.py mirrors actor tp/pp/ep onto ref
CANDIDATES = {
    "baseline": {},
    "g001-01": {"tp": 1, "pp": 2, "ep": 4, "ref_tp": 1, "ref_pp": 2, "ref_ep": 4},
    "g001-02": {"rollout_tp": 8},
    "g002-01": {"tp": 2, "pp": 4, "ep": 2, "ref_tp": 2, "ref_pp": 4, "ref_ep": 2, "rollout_tp": 8},
    "g002-02": {"tp": 4, "pp": 2, "ep": 4, "ref_tp": 4, "ref_pp": 2, "ref_ep": 4, "rollout_tp": 8},
}

# measured clean steady-state steps (phases without ref/wsync pollution)
MEASURED = {  # name: (step_seconds, gen, olp, ref, upd, wsync)
    "baseline": (29.7, 8.68, 1.56, 2.94, 8.96, 7.43),
    "g001-01": (30.8, 8.73, 1.88, 3.03, 9.82, 7.23),
    "g001-02": (28.7, 6.70, 1.80, 2.70, 10.40, 7.00),
    "g002-01": (28.7, 6.70, 1.78, 2.42, 9.67, 7.96),
    "g002-02": (27.8, 6.80, 1.60, 2.80, 9.50, 7.10),
}

print(f"\n{'config':<10} {'pred_step':>9} {'meas_step':>9} {'ratio':>6} | pred phases: gen olp ref upd wsync other | bottleneck")
for name, cand in CANDIDATES.items():
    r = predict(context, cand)
    p = r["phases"]
    m = MEASURED[name]
    print(f"{name:<10} {r['step_seconds']:>9.2f} {m[0]:>9.2f} {r['step_seconds']/m[0]:>6.2f} | "
          f"{p['gen']['seconds']:5.2f} {p['old_log_prob']['seconds']:5.2f} {p['ref']['seconds']:5.2f} "
          f"{p['update_actor']['seconds']:5.2f} {p['weight_sync']['seconds']:5.2f} {p['other']['seconds']:5.2f} | {r['bottleneck']}")
    print(f"{'':<10} meas phases: gen={m[1]:.2f} olp={m[2]:.2f} ref={m[3]:.2f} upd={m[4]:.2f} wsync={m[5]:.2f} "
          f"peak_pred={r['peak_gib']:.1f}GiB ({r['peak_phase']})")
