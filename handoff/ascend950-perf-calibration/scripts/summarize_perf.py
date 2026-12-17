"""Summarize perf950_full.json: per-rep steady-state medians and selection metadata."""
import json, statistics

d = json.load(open(r"/mnt/share/w00889319/perf950_full.json"))

for name in ["baseline", "g001-01", "g001-02", "g002-01", "g002-02"]:
    print(f"===== {name} =====")
    for rep, r in sorted(d[name].items()):
        steps = r["steps"]
        # steady state = steps 2..4 (skip warmup step 1)
        tps = [steps[k]["tokens_per_second_per_npu"] for k in ("2", "3", "4") if k in steps]
        med = statistics.median(tps)
        print(f"  {rep}: file_median={r['median_throughput']:.3f}  steady_median={med:.3f}  elapsed={r['elapsed_seconds']:.0f}s")
        for k in sorted(steps, key=int):
            s = steps[k]
            t = s["timings_seconds"]
            print(f"    step{k}: tok={s['tokens']} {s['tokens_per_second_per_npu']:.2f} tok/s | "
                  f"gen={t['gen']:.1f} olp={t['old_log_prob']:.1f} ref={t['ref']:.1f} "
                  f"upd={t['update_actor']:.1f} wsync={t['update_weights']:.1f} step={t['step']:.1f}")

for meta in ["selection.json", "selected-config.json"]:
    print(f"\n===== {meta} =====")
    print(json.dumps(d[meta], indent=1)[:2000])
