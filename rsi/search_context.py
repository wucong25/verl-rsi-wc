"""Build provenance-bearing model/hardware descriptors without training outcomes."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

from .search_policy import write


def build(model, topology_path, probe_path, cards=16):
    configuration = model / "config.json"
    index = model / "model.safetensors.index.json"
    config = json.loads(configuration.read_text())
    config = config.get("text_config", config)
    topology = json.loads(topology_path.read_text())
    rows = {}
    for line in probe_path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("world_size") == cards and "samples" in row:
            rows[row["local_rank"]] = row
    if set(rows) != set(range(cards)):
        raise ValueError(f"Expected {cards} complete rank probe records; got {sorted(rows)}")
    samples = [next(s for s in rows[rank]["samples"] if s["mib"] == 128) for rank in range(cards)]
    capacities = [v.get("hbm_capacity_gib") for v in topology["devices"].values()]
    if len(capacities) != cards or any(not v for v in capacities):
        raise ValueError("Missing hardware HBM capacities")
    context = {"cards": cards, "hbm_capacity_gib": min(capacities),
               "weight_gib": json.loads(index.read_text())["metadata"]["total_size"] / 2**30,
               "model_layers": config["num_hidden_layers"], "hidden_size": config["hidden_size"],
               "num_experts": config.get("num_experts", 0), "experts_per_token": config.get("num_experts_per_tok", 0),
               "sequence_tokens": 3072,
               "h2d_gb_s": statistics.median(s["h2d_gb_s"] for s in samples),
               "allreduce_algorithm_gb_s": statistics.median(s["allreduce_algorithm_gb_s"] for s in samples),
               "hardware_labels": sorted({v.get("chip_name", "unknown") for v in topology["devices"].values()}),
               "measurement_scope": {"mib": 128, "ranks": list(range(cards)), "collective": "all_reduce",
                                     "h2d": "pinned host copy, wall clock including synchronization, CPU NUMA uncontrolled",
                                     "bandwidth": "synthetic algorithm rate; NOT trace active bandwidth or physical utilization"},
               "sources": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in (configuration, index, topology_path, probe_path)}}
    return context


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--topology", type=Path, required=True)
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    write(args.output, build(args.model, args.topology, args.probe))


if __name__ == "__main__":
    main()
