"""Extract per-rep steady-state timings + selection artifacts from perf-950."""
import json
from pathlib import Path

root = Path("/data/verl-rsi/perf-950")
out = {}
for d in ["baseline", "g001-01", "g001-02", "g002-01", "g002-02"]:
    out[d] = {}
    for rep in ("rep-0", "rep-1"):
        p = root / d / rep / "result.json"
        if p.exists():
            out[d][rep] = json.loads(p.read_text())
for name in ("selection.json", "pareto.json", "selected-config.json", "plan.json", "experiment.json"):
    p = root / name
    if p.exists():
        out[name] = json.loads(p.read_text())
Path("/mnt/share/w00889319/perf950_full.json").write_text(json.dumps(out, indent=1))
print("ok, keys:", sorted(out.keys()))
