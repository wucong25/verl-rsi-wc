"""LOO calibration experiment: raw physics vs FeedbackModel-calibrated predictions on 950.

Measured targets: clean steady-state steps only (step>=2, ref<=5s, wsync<=10s),
median per phase across both reps. Phase update_weights maps to model weight_sync.
"""
import json
import os
import math
import statistics
import sys

sys.path.insert(0, os.environ.get("RSI_ROOT", "/mnt/share/w00889319/verl-rsi-wc"))
from rsi.analyze.inputs import load_document, task_id
from rsi.analyze.physics import predict
from rsi.knowledge.feedback import FeedbackModel

context = load_document(sys.argv[1] if len(sys.argv) > 1 else "/mnt/share/w00889319/physics-950.json")
tid = task_id(context)

CANDIDATES = {
    "baseline": {},
    "g001-01": {"tp": 1, "pp": 2, "ep": 4, "ref_tp": 1, "ref_pp": 2, "ref_ep": 4},
    "g001-02": {"rollout_tp": 8},
    "g002-01": {"tp": 2, "pp": 4, "ep": 2, "ref_tp": 2, "ref_pp": 4, "ref_ep": 2, "rollout_tp": 8},
    "g002-02": {"tp": 4, "pp": 2, "ep": 4, "ref_tp": 4, "ref_pp": 2, "ref_ep": 4, "rollout_tp": 8},
}

full = json.load(open(os.environ.get("PERF_FULL", "/mnt/share/w00889319/perf950_full.json")))
PHASE_MAP = {"gen": "gen", "old_log_prob": "old_log_prob", "ref": "ref",
             "update_actor": "update_actor", "weight_sync": "update_weights"}

measured = {}
for name in CANDIDATES:
    clean = []
    for rep in ("rep-0", "rep-1"):
        for idx, s in full[name][rep]["steps"].items():
            t = s["timings_seconds"]
            if int(idx) >= 2 and t["ref"] <= 5 and t["update_weights"] <= 10:
                clean.append(t)
    assert clean, name
    phases = {m: statistics.median(t[v] for t in clean) for m, v in PHASE_MAP.items()}
    step = statistics.median(t["step"] for t in clean)
    measured[name] = {"phases": phases, "step": step, "n_clean": len(clean)}

print("== measured clean steady-state (median of n steps) ==")
for name, m in measured.items():
    p = m["phases"]
    print(f"{name:<9} n={m['n_clean']} step={m['step']:5.2f} | gen={p['gen']:5.2f} olp={p['old_log_prob']:4.2f} "
          f"ref={p['ref']:4.2f} upd={p['update_actor']:5.2f} wsync={p['weight_sync']:4.2f}")


def record(name):
    m = measured[name]
    return {"task_id": tid, "config": CANDIDATES[name],
            "result": {"status": "ok", "phases": dict(m["phases"]),
                       "step_seconds": m["step"], "hbm_gib": 59.2}}


def spearman(pred, meas):
    n = len(pred)
    rp = {k: i for i, k in enumerate(sorted(pred, key=pred.get))}
    rm = {k: i for i, k in enumerate(sorted(meas, key=meas.get))}
    d2 = sum((rp[k] - rm[k]) ** 2 for k in pred)
    return 1 - 6 * d2 / (n * (n * n - 1))


names = list(CANDIDATES)
print("\n== leave-one-out: FeedbackModel trained on other 4 ==")
print(f"{'held-out':<9} {'raw_pred':>8} {'cal_pred':>8} {'measured':>8} {'raw_err':>7} {'cal_err':>7}")
raw_all, cal_all, meas_all = {}, {}, {}
raw_errs, cal_errs = [], []
for held in names:
    fm = FeedbackModel(context, [record(n) for n in names if n != held])
    out = fm.prediction(CANDIDATES[held])
    raw = predict(context, CANDIDATES[held])
    m = measured[held]["step"]
    raw_all[held], cal_all[held], meas_all[held] = raw["step_seconds"], out["step_seconds"], m
    re_, ce = abs(math.log(raw["step_seconds"] / m)), abs(math.log(out["step_seconds"] / m))
    raw_errs.append(re_)
    cal_errs.append(ce)
    print(f"{held:<9} {raw['step_seconds']:>8.2f} {out['step_seconds']:>8.2f} {m:>8.2f} {re_:>7.1%} {ce:>7.1%}")
print(f"mean log-MAE: raw={statistics.mean(raw_errs):.1%}  calibrated={statistics.mean(cal_errs):.1%}")
print(f"spearman: raw={spearman(raw_all, meas_all):.2f}  calibrated={spearman(cal_all, meas_all):.2f}")

print("\n== baseline-only calibration (1 sample) -> predict candidates ==")
fm = FeedbackModel(context, [record("baseline")])
print(f"{'config':<9} {'cal_pred':>8} {'measured':>8} {'err':>7}  per-phase calibrated vs measured (gen/upd/wsync)")
for name in names[1:]:
    out = fm.prediction(CANDIDATES[name])
    m = measured[name]
    p, mp = out["phases"], m["phases"]
    err = abs(math.log(out["step_seconds"] / m["step"]))
    print(f"{name:<9} {out['step_seconds']:>8.2f} {m['step']:>8.2f} {err:>7.1%}  "
          f"gen {p['gen']:5.2f}/{mp['gen']:5.2f}  upd {p['update_actor']:5.2f}/{mp['update_actor']:5.2f}  "
          f"wsync {p['weight_sync']:5.2f}/{mp['weight_sync']:5.2f}")

print("\n== per-phase global residuals (log ratio measured/predicted), all 5 ==")
fm = FeedbackModel(context, [record(n) for n in names])
for name in names:
    raw = predict(context, CANDIDATES[name])
    m = measured[name]
    r = {ph: math.log(m["phases"][ph] / raw["phases"][ph]["seconds"]) for ph in PHASE_MAP}
    print(f"{name:<9} " + "  ".join(f"{ph}={math.exp(v):5.1f}x" for ph, v in r.items()))
