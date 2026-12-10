"""Prospective cold high-order versus random search on the frozen Qwen workload."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from rsi.sandbox import process as subprocess
import time

import rsi.plugins.targets.verl.qwen35 as adapter
from rsi.search.baseline import eligible, fingerprint, summarize, write
from rsi.search.high_order import PolicyV3, SETTINGS, VERSION


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prediction_errors(rows):
    selected = [r for r in rows if r["result"]["status"] == "ok"]
    mature = [r for r in selected if r["forecast"]["observations_before"] >= 3]
    def errors(items):
        if not items:
            return {"count": 0}
        return {"count": len(items), **{name + "_mae": sum(abs(r["result"]["gain"] - r["forecast"][name]) for r in items) / len(items)
                                      for name in ("predicted_gain", "baseline_gain", "observed_mean_gain")}}
    return {"all_completed": errors(selected), "after_three_observations": errors(mature),
            "note": "Gain errors conditional on successful runs; OOMs are not assigned fabricated throughput."}


def report(output):
    protocol = json.loads((output / "protocol.json").read_text())
    baseline = json.loads((output / "reference.json").read_text())
    completion = json.loads((output / "complete.json").read_text()) if (output / "complete.json").exists() else {}
    certified = all(completion.get(k) is True for k in ("complete", "source_unchanged", "search_unchanged", "launcher_unchanged"))
    results = {}
    for mode in ("random", "high_order"):
        rows = [json.loads(p.read_text()) for p in sorted((output / mode).glob("trial-*/observation.json"))]
        configs = [fingerprint(r["config"]) for r in rows]
        space = {fingerprint(c) for c in protocol["space"]}
        if len(set(configs)) != len(configs) or not set(configs) <= space:
            raise ValueError("Duplicate or out-of-space observations")
        if certified and len(rows) != protocol["trials"]:
            raise ValueError("Completion marker has missing observations")
        engine = PolicyV3(mode, protocol["space"], adapter.BASE, protocol["task"], protocol["seed"], protocol["context"])
        elapsed, best, curve = 0., baseline["throughput"], []
        for i, row in enumerate(rows):
            chosen, audit = engine.propose(baseline)
            saved = json.loads((output / mode / f"proposal-{i+1:03d}.json").read_text())
            if chosen != row["config"] or audit != saved or row["proposal_sha256"] != sha(output / mode / f"proposal-{i+1:03d}.json"):
                raise ValueError("Prospective prediction/replay mismatch")
            expected = next(r for r in audit["ranking"] if r["selected"])
            forecast = {k: expected[k] for k in ("predicted_gain", "sigma", "predicted_seconds")}
            forecast.update(audit["null_predictions"], observations_before=audit["observations_before"])
            if forecast != row["forecast"]:
                raise ValueError("Prediction changed after observing result")
            engine.observe(chosen, row["result"])
            elapsed += row["result"]["elapsed_seconds"] * 16
            if eligible(row["result"], baseline, 64):
                best = max(best, row["result"]["throughput"])
            curve.append({"trial": i+1, "device_seconds": elapsed, "best_throughput": best})
        results[mode] = summarize(rows, baseline, 64, 16) | {"predictions": prediction_errors(rows), "curve": curve, "observations": rows}
    common = min(r["device_seconds"] for r in results.values())
    at_common = {mode: max([baseline["throughput"]] + [p["best_throughput"] for p in r["curve"] if p["device_seconds"] <= common]) for mode, r in results.items()}
    summary = {"kind": "prospective single-seed hardware experiment", "version": VERSION,
               "seed": protocol["seed"], "baseline": baseline, "results": results,
               "complete": certified, "integrity": completion,
               "common_npu_hours": common/3600, "best_at_common_compute": at_common,
               "gain_difference_at_common_compute": (at_common["high_order"]-at_common["random"])/baseline["throughput"],
               "limits": ["One search seed cannot establish statistical superiority",
                          "Only one hardware/model task: physical feature transfer is untested",
                          "Four-step reward guards do not establish convergence",
                          "Method was designed after earlier experiments; fresh outcomes and frozen protocol prevent look-ahead, not historical design bias"]}
    write(output / "report.json", summary)
    lines = ["# 高阶 RSI 与随机搜索：真机对照", "", f"搜索 seed：{protocol['seed']}；完成：{summary['complete']}。", "",
             "| 策略 | 尝试 | 最佳 tokens/s/NPU | 相对基线 | OOM | NPU·小时 |",
             "|---|---:|---:|---:|---:|---:|"]
    for mode, r in results.items():
        lines.append(f"| {mode} | {r['trials']} | {r['best_throughput']:.3f} | {r['best_gain']:+.2%} | {r['oom_fraction']:.1%} | {r['device_seconds']/3600:.3f} |")
    lines += ["", f"共同实际算力截面：{common/3600:.3f} NPU·小时；高阶减随机的基线归一化收益差：{summary['gain_difference_at_common_compute']:+.2%}。", "",
              "逐候选运行前预测、预测误差、原始结果与累计曲线见 report.json。单 seed 仅为探索性证据，不宣称统计显著优势。"]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return summary


def campaign(args):
    stage, output = args.stage.resolve(), args.output.resolve()
    if not output.is_relative_to(stage):
        raise ValueError("Output must be under the existing frozen stage")
    output.mkdir(parents=True, exist_ok=True)
    with adapter.exclusive(output / "controller.lock"):
        context = json.loads(args.context.read_text())
        source = Path(__file__).resolve().parents[2]
        protocol = {"version": VERSION, "settings": SETTINGS, "seed": args.seed, "trials": args.trials,
                    "total_seconds": args.total_seconds, "timeout": args.timeout, "space": adapter.candidates(),
                    "context": context, "task": {"adapter": "frozen-qwen35-geo3k", "context_sha": sha(args.context)},
                    "code": adapter.code_snapshot(stage), "search_code": adapter.tree_digest(source),
                    "launcher_sha": sha(stage / "run-arm.sh"), "historical_observations": 0,
                    "endpoints": {"primary": "best eligible throughput at common actual device time",
                                  "secondary": "best eligible throughput after six attempts; prospective gain MAE",
                                  "guards": "tokens +/-5%, reward drop <=.03, HBM <=64GiB, gain >=3%"}}
        protocol_path = output / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Frozen protocol differs")
        write(protocol_path, protocol)
        reference = output / "reference.json"
        if reference.exists():
            baseline = json.loads(reference.read_text())
        else:
            print("START shared baseline", flush=True)
            baseline = adapter.execute(stage, str((output / "baseline").relative_to(stage)), adapter.BASE, args.timeout, protocol["code"])
            write(reference, baseline)
        if baseline["status"] != "ok":
            raise RuntimeError("Baseline failed; no candidate experiments started")
        cap = max(0., (args.total_seconds - baseline["elapsed_seconds"])/2)
        results = {mode: [] for mode in ("random", "high_order")}
        engines = {mode: PolicyV3(mode, protocol["space"], adapter.BASE, protocol["task"], args.seed, context) for mode in results}
        order = list(results)
        random.Random(args.seed).shuffle(order)
        stopped = set()
        for iteration in range(args.trials):
            for mode in (order if iteration % 2 == 0 else list(reversed(order))):
                if mode in stopped:
                    continue
                if adapter.tree_digest(source) != protocol["search_code"] or sha(stage / "run-arm.sh") != protocol["launcher_sha"]:
                    raise RuntimeError("Frozen implementation changed")
                engine = engines[mode]
                config, audit = engine.propose(baseline)
                if config is None:
                    write(output / mode / "exhausted.json", audit)
                    stopped.add(mode)
                    continue
                directory = output / mode / f"trial-{iteration+1:03d}"
                record_path = directory / "observation.json"
                proposal_path = output / mode / f"proposal-{iteration+1:03d}.json"
                if record_path.exists():
                    row = json.loads(record_path.read_text())
                    if row["config"] != config or json.loads(proposal_path.read_text()) != audit:
                        raise ValueError("Resume decision mismatch")
                else:
                    if directory.exists():
                        raise RuntimeError("Interrupted trial requires explicit process/cost reconciliation")
                    remaining = cap - sum(r["result"]["elapsed_seconds"] for r in results[mode])
                    if remaining < 120:
                        write(output / mode / "budget-stop.json", {"remaining_seconds": remaining})
                        stopped.add(mode)
                        continue
                    write(proposal_path, audit)  # Forecast is sealed BEFORE running candidate.
                    choice = next(r for r in audit["ranking"] if r["selected"])
                    forecast = {k: choice[k] for k in ("predicted_gain", "sigma", "predicted_seconds")}
                    forecast.update(audit["null_predictions"], observations_before=audit["observations_before"])
                    print(f"START {mode} {iteration+1} {json.dumps(config)}", flush=True)
                    started = time.monotonic()
                    try:
                        result = adapter.execute(stage, str(directory.relative_to(stage)), config, min(args.timeout, remaining), protocol["code"])
                    except (ValueError, subprocess.SubprocessError) as error:
                        result = {"status": "invalid_config", "error": str(error), "elapsed_seconds": time.monotonic()-started}
                    result["gain"] = result["throughput"]/baseline["throughput"]-1 if eligible(result, baseline, 64) else -.25
                    row = {"config": config, "result": result, "forecast": forecast, "proposal_sha256": sha(proposal_path)}
                    write(record_path, row)
                    print(f"DONE {mode} {iteration+1} {json.dumps(result)}", flush=True)
                results[mode].append(row)
                engine.observe(config, row["result"])
                write(output / "progress.json", {m: summarize(rows, baseline, 64, 16) for m, rows in results.items()})
        complete = {"complete": all(len(rows) == args.trials for rows in results.values()),
                    "source_unchanged": adapter.code_snapshot(stage) == protocol["code"],
                    "search_unchanged": adapter.tree_digest(source) == protocol["search_code"],
                    "launcher_unchanged": sha(stage / "run-arm.sh") == protocol["launcher_sha"],
                    "candidate_seconds": {m: sum(r["result"]["elapsed_seconds"] for r in rows) for m, rows in results.items()},
                    "baseline_seconds": baseline["elapsed_seconds"], "per_policy_seconds_cap": cap}
        write(output / "complete.json", complete)
        report(output)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stage", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--context", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=20261210)
    cli.add_argument("--trials", type=int, default=6)
    cli.add_argument("--timeout", type=int, default=1500)
    cli.add_argument("--total-seconds", type=int, default=17500)
    args = cli.parse_args()
    if args.trials < 1 or args.timeout < 120 or args.total_seconds < args.timeout:
        cli.error("Invalid budget")
    campaign(args)


if __name__ == "__main__":
    main()
