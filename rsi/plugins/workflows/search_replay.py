"""Import measured Qwen3.5 experience and run explicitly retrospective controls.

This is an offline finite-table replay, NOT fresh training or cross-hardware
validation. Missing configurations are excluded rather than imputed as successes.
"""

import argparse
import json
from pathlib import Path
import statistics

from rsi.plugins.targets.verl.qwen35 import ACTOR, BASE, ROLLOUT, TRANSFORMER, POLICIES
from rsi.search.baseline import Policy, eligible, fingerprint, summarize, write
from rsi.search.interactions import PolicyV2


def import_experience(evidence):
    report = json.loads((evidence / "continuation-screen.json").read_text())
    selection = json.loads((evidence / "selection-final.json").read_text())
    lock = json.loads((evidence / "continuation-lock.json").read_text())
    task = {"model": "Qwen3.5-35B-A3B", "hardware": "Ascend-16x64GiB",
            "cards": 16, "hbm_gib": 64, "algorithm": "grpo", "precision": "bfloat16",
            "backend": "mindspeed-megatron", "sequence": [1024, 2048], "batch": [32, 32, 1],
            "dataset": "geo3k", "rollout_n": 5, "source_code": lock["code"]}
    configs = {"rollout-tp4": BASE | {ROLLOUT + "tensor_model_parallel_size": 4},
               "resident-kv40": BASE | {ACTOR + "param_offload": False, ROLLOUT + "gpu_memory_utilization": .4},
               "block12": BASE | {TRANSFORMER + "recompute_method": "block", TRANSFORMER + "recompute_num_layers": 12},
               "combined": BASE | selection["overrides"],
               "resident-actor": BASE | {ACTOR + "param_offload": False},
               "block-one": BASE | {TRANSFORMER + "recompute_method": "block"}}

    def convert(row):
        return {"status": "ok", "throughput": row["steady"]["throughput"],
                "tokens": row["steady"]["tokens"], "reward": row["mean_step_metrics"]["critic/score/mean"],
                "hbm_gib": row["hbm_peak_gib"],
                "phases": {k.removeprefix("timing_s/"): v for k, v in row["mean_step_metrics"].items()
                           if k.startswith("timing_s/")}}

    baseline = convert(report["baseline"])
    observations = []
    for name, config in configs.items():
        if name in selection["failures"]:
            result = {"status": "oom", "hbm_gib": selection["failures"][name]["hbm_peak_gib"], "gain": -.25}
        else:
            result = convert(report["comparison"][name])
            result["gain"] = result["throughput"] / baseline["throughput"] - 1 if eligible(result, baseline, 64) else -.25
        observations.append({"task": task, "config": config, "result": result, "source": name})
    return {"schema": 1, "task": task, "baseline": baseline, "observations": observations,
            "historical_cost": "Wall times unavailable in published evidence; do not claim equal total historical compute.",
            "out_of_space": ["pp1-ep16", "offload-50"],
            "lessons": ["resident-actor with KV=.6 exhausted HBM; KV=.4 combination succeeded",
                        "block1 exhausted activation memory; block12 succeeded",
                        "rolloutTP4 reduced end-to-end throughput despite faster generation",
                        "resident+KV.4+block12 improved performance; revalidate before reuse"]}


def replay(experience, seeds=100, trials=3, policy_version="v1"):
    observations = experience["observations"]
    table = {fingerprint(r["config"]): r["result"] for r in observations}
    space = sorted([r["config"] for r in observations],
                   key=lambda c: (sum(c[k] != BASE[k] for k in BASE), fingerprint(c)))
    summaries = {p: [] for p in POLICIES}
    traces = []
    baseline = experience["baseline"] | {"elapsed_seconds": 1}
    policy_class = PolicyV2 if policy_version == "v2" else Policy
    unit_memories = [r | {"result": r["result"] | {"elapsed_seconds": 1}} for r in observations]
    for seed in range(seeds):
        for mode in POLICIES:
            engine = policy_class(mode, space, BASE, experience["task"], seed, unit_memories)
            rows = []
            for step in range(min(trials, len(space))):
                config, ranking = engine.propose(baseline)
                if config is None:
                    break
                # Only the selected outcome is revealed. Equal one-unit query cost
                # is explicit because historical startup/OOM wall times are absent.
                result = table[fingerprint(config)] | {"elapsed_seconds": 1}
                engine.observe(config, result)
                rows.append({"config": config, "result": result})
                if seed == 0:
                    traces.append({"policy": mode, "step": step + 1, "config": config,
                                   "result": result, "ranking": ranking})
            summary = summarize(rows, baseline, 64, 16)
            summary.pop("device_seconds")
            summaries[mode].append(summary)
    aggregate = {}
    for mode, rows in summaries.items():
        hits = [r["first_effective_trial"] for r in rows if r["first_effective_trial"] is not None]
        aggregate[mode] = {"mean_best_throughput": statistics.mean(r["best_throughput"] for r in rows),
                           "mean_best_gain": statistics.mean(r["best_gain"] for r in rows),
                           "success_fraction": len(hits) / len(rows),
                           "mean_first_effective_if_success": statistics.mean(hits) if hits else None,
                           "mean_oom_fraction": statistics.mean(r["oom_fraction"] for r in rows)}
    return {"kind": "retrospective finite-table replay", "policy_version": policy_version,
            "cost_basis": "synthetic unit cost for baseline, history and queries; does not validate cost-aware ranking",
            "seeds": seeds, "trials_per_policy": trials,
            "candidate_count": len(space), "aggregate": aggregate, "runs": summaries, "example_traces": traces,
            "limits": ["Equal query counts only; wall-time compute equivalence is NOT demonstrated",
                       "Warm RSI sees historical same-task outcomes, including the winner; measures reuse, not discovery",
                       "Policy developed after these experiments; cold replay is not a prospective unbiased test",
                       "Six observed configurations are a selected subset, not the full search space",
                       "No new model or hardware transfer measured; multiple replay seeds are not hardware repeats"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--policy-version", choices=("v1", "v2"), default="v1")
    args = parser.parse_args()
    if args.seeds < 1 or args.trials < 1:
        parser.error("positive seeds and trials required")
    experience = import_experience(args.evidence)
    write(args.output / "experience.json", experience)
    write(args.output / "replay.json", replay(experience, args.seeds, args.trials, args.policy_version))


if __name__ == "__main__":
    main()
