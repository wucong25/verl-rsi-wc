"""Compare sealed, fixed-space searches at a common measured budget."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics

from rsi.cli.efficiency import campaign_report
from rsi.analyze.inputs import apply_candidate
from rsi.core.contracts import BENCHMARK_ARMS
from rsi.core.identity import fingerprint
from rsi.evaluate.search_metrics import compare_curves, paired_interval
from rsi.record.io import write


def load(directory, name):
    return json.loads((directory/name).read_text(encoding="utf-8"))


def coverage(directory, script, attempts):
    configs, rounds = [], []
    for index in range(1, attempts+1):
        observation = load(directory, f"trial-{index:03d}/observation.json")
        ranking = load(directory, f"proposal-{index:03d}.json")["ranking"]
        configs.append(fingerprint(apply_candidate(script, observation["config"])))
        safe = {fingerprint(apply_candidate(script, row["config"])) for row in ranking
                if not row.get("blocked") and row.get("memory_safe_estimate")}
        rejected = [row for row in ranking if not row.get("blocked")
                    and row.get("memory_safe_estimate") is False]
        rounds.append({"ranked": len(ranking), "admissible_distinct": len(safe),
                       "memory_filtered": len(rejected),
                       "memory_filter_stages": dict(Counter(stage for row in rejected
                                                           for stage in row.get("blocking_stages", ())))})
    return {"selected_sequence": configs, "distinct_selected": len(set(configs)), "rounds": rounds}


def compare(directories, paired=False):
    required_arms = {"random", "adaptive"} if paired else set(BENCHMARK_ARMS)
    seeds = defaultdict(dict)
    template = None
    for directory in directories:
        protocol = load(directory, "protocol.json")
        complete = load(directory, "complete.json")
        evolution = protocol.get("evolution") or {}
        arm, seed = evolution.get("benchmark_arm"), protocol["seed"]
        if (arm not in required_arms or arm in seeds[seed] or not complete["integrity"]
                or not complete["attempts"] or complete["stop"] in ("user_stop", "UNVERIFIED")):
            raise ValueError("Require one intact finished run for every benchmark arm and seed")
        if paired and (not protocol.get("require_reward", True) or protocol.get("max_peak_gib") is None):
            raise ValueError("Paired search requires quality and memory admission")
        common = {k: v for k, v in protocol.items() if k not in ("seed", "evolution")}
        common["evolution"] = {k: v for k, v in evolution.items() if k != "benchmark_arm"}
        if template is None:
            template = common
        if common != template:
            raise ValueError("Benchmark runs differ in workload, history, budget, or source")
        seeds[seed][arm] = directory
    if len(seeds) < 2 or any(group.keys() != required_arms for group in seeds.values()):
        raise ValueError("Supply every required arm for at least two distinct seeds")
    per_seed = {}
    deltas = []
    device_hour_deltas = []
    distinct_configs = set()
    for seed, group in sorted(seeds.items()):
        baselines = [load(p, "reference.json") for p in group.values()]
        if any(b != baselines[0] for b in baselines[1:]):
            raise ValueError("The arms of each seed must share the measured baseline")
        runs = {arm: campaign_report(p, require_prompt_match=paired) for arm, p in group.items()}
        observed = {arm: coverage(p, template["context"]["script"], runs[arm]["attempts"])
                    for arm, p in group.items()}
        sequences = [tuple(row["selected_sequence"]) for row in observed.values()]
        distinct_configs.update(config for sequence in sequences for config in sequence)
        separates_adaptive_random = observed["adaptive"]["selected_sequence"] != observed["random"]["selected_sequence"]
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
        device_hour_deltas.append(common["scores"]["adaptive"]["gain_per_device_hour"]
                                  - common["scores"]["random"]["gain_per_device_hour"])
        per_seed[seed] = dict(common, runs=runs, coverage=observed,
                              distinct_selected=len({config for sequence in sequences for config in sequence}),
                              different_adaptive_random_sequences=separates_adaptive_random)
    interval = paired_interval(deltas)
    cost_interval = paired_interval(device_hour_deltas)
    different = sum(row["different_adaptive_random_sequences"] for row in per_seed.values())
    return {"per_seed": per_seed, "adaptive_minus_random_gain": deltas,
            "paired_gain_interval": interval,
            "paired_gain_per_device_hour_interval": cost_interval,
            "supports_repeated_superiority": (len(deltas) >= 5 and different == len(deltas)
                                              and interval["positive_lower_bound"]
                                              and cost_interval["positive_lower_bound"]),
            "median_adaptive_minus_random_gain": statistics.median(deltas),
            "adaptive_seed_wins": sum(delta > 0 for delta in deltas),
            "distinct_selected": len(distinct_configs),
            "seeds_with_distinct_adaptive_random_sequences": different}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--paired", action="store_true", help="Require only random and adaptive arms per seed")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write(args.output, compare(args.run, paired=args.paired))


if __name__ == "__main__":
    main()
