"""Signal vs noise: per-phase spread within-config (clean steps) vs across-config."""
import json, statistics

full = json.load(open("/mnt/share/w00889319/perf950_full.json"))
names = ["baseline", "g001-01", "g001-02", "g002-01", "g002-02"]
PHASES = ["gen", "old_log_prob", "ref", "update_actor", "update_weights", "step"]

per_config = {}
for name in names:
    rows = []
    for rep in ("rep-0", "rep-1"):
        for idx, s in full[name][rep]["steps"].items():
            if int(idx) >= 2:
                rows.append(s["timings_seconds"])
    per_config[name] = rows

print(f"{'phase':<14} {'within_cfg_std':>14} {'across_cfg_std':>14} {'across_mean':>11}  signal/noise")
for ph in PHASES:
    means, within = [], []
    for name in names:
        vals = [t[ph] for t in per_config[name]]
        means.append(statistics.mean(vals))
        within.append(statistics.pstdev(vals))
    w = statistics.mean(within)
    a = statistics.pstdev(means)
    print(f"{ph:<14} {w:>14.2f} {a:>14.2f} {statistics.mean(means):>11.2f}  {a/max(w,1e-9):.2f}")

print("\nper-step phase values (all steps 2-4, both reps):")
for name in names:
    print(f"  {name}:")
    for rep in ("rep-0", "rep-1"):
        for idx, s in sorted(full[name][rep]["steps"].items(), key=lambda kv: int(kv[0])):
            if int(idx) >= 2:
                t = s["timings_seconds"]
                print(f"    {rep} s{idx}: gen={t['gen']:5.2f} olp={t['old_log_prob']:4.2f} ref={t['ref']:6.2f} "
                      f"upd={t['update_actor']:6.2f} wsync={t['update_weights']:6.2f} step={t['step']:6.2f}")
