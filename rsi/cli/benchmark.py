"""Compare sealed, fixed-space searches at a common measured budget."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from rsi.cli.efficiency import campaign_report
from rsi.core.contracts import BENCHMARK_ARMS
from rsi.evaluate.search_metrics import compare_curves
from rsi.record.io import write


def load(directory, name):
    return json.loads((directory/name).read_text(encoding="utf-8"))


def compare(directories):
    seeds = defaultdict(dict)
    template = None
    for directory in directories:
        protocol = load(directory, "protocol.json")
        complete = load(directory, "complete.json")
        evolution = protocol.get("evolution") or {}
        arm, seed = evolution.get("benchmark_arm"), protocol["seed"]
        if (arm not in BENCHMARK_ARMS or arm in seeds[seed] or not complete["integrity"]
                or not complete["attempts"] or complete["stop"] in ("user_stop", "UNVERIFIED")):
            raise ValueError("Require one intact finished run for every benchmark arm and seed")
        common = {k: v for k, v in protocol.items() if k not in ("seed", "evolution")}
        common["evolution"] = {k: v for k, v in evolution.items() if k != "benchmark_arm"}
        if template is None:
            template = common
        if common != template:
            raise ValueError("Benchmark runs differ in workload, history, budget, or source")
        seeds[seed][arm] = directory
    if len(seeds) < 2 or any(group.keys() != set(BENCHMARK_ARMS) for group in seeds.values()):
        raise ValueError("Supply all five arms for at least two distinct seeds")
    per_seed = {}
    deltas = []
    for seed, group in sorted(seeds.items()):
        baselines = [load(p, "reference.json") for p in group.values()]
        if any(b != baselines[0] for b in baselines[1:]):
            raise ValueError("The arms of each seed must share the measured baseline")
        runs = {arm: campaign_report(p) for arm, p in group.items()}
        common = compare_curves({arm: run["curve"] for arm, run in runs.items()})
        baseline = baselines[0]["throughput"]
        cards = template["context"]["hardware"]["cards"]
        best_gain = max(score["gain"] for score in common["scores"].values())
        for arm, score in common["scores"].items():
            score["best_valid_throughput"] = baseline*(1+score["gain"])
            score["gain_per_device_hour"] = score["gain"]*3600/(cards*common["common_seconds"])
            score["relative_regret"] = (best_gain-score["gain"])/(1+best_gain)
            score["time_to_best_s"] = next((point["seconds"] for point in runs[arm]["curve"]
                                            if point["gain"] >= score["gain"]), None) if score["gain"] else 0.
        deltas.append(common["scores"]["adaptive"]["gain"]-common["scores"]["random"]["gain"])
        per_seed[seed] = dict(common, runs=runs)
    return {"per_seed": per_seed, "adaptive_minus_random_gain": deltas,
            "median_adaptive_minus_random_gain": statistics.median(deltas),
            "adaptive_seed_wins": sum(delta > 0 for delta in deltas)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.run))


if __name__ == "__main__":
    main()
