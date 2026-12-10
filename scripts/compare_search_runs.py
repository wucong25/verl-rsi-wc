"""Compare completed search trajectories without treating forecasts as measurements.

Run from the repository root with ``python -m scripts.compare_search_runs``.
Candidate-only clocks include every attempt. End-to-end clocks also include
baseline and recorded startup failures. Curves change only when results arrive.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from rsi.evaluate.checks import performance_checks


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cost(result):
    value = result["elapsed_seconds"]
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid execution cost")
    return value


def trajectory(root, arm=None, startup_seconds=0, expected_attempts=6):
    baseline = load(root / "reference.json")
    checks = performance_checks(64)
    if not checks.evaluate(baseline, baseline).passed:
        raise ValueError("Invalid baseline")
    trial_root = root / arm if arm else root
    paths = sorted(trial_root.glob("trial-*/observation.json"))
    if len(paths) != expected_attempts or not paths:
        raise ValueError(f"Expected six completed attempts, found {len(paths)}")
    elapsed, best, rows = 0., baseline["throughput"], []
    for index, path in enumerate(paths, 1):
        if path.parent.name != f"trial-{index:03d}":
            raise ValueError("Nonconsecutive attempts")
        observation = load(path)
        result = observation["result"]
        elapsed += cost(result)
        qualified = checks.evaluate(result, baseline).passed
        if qualified:
            best = max(best, result["throughput"])
        proposal_path = trial_root / f"proposal-{index:03d}.json"
        proposal = load(proposal_path) if proposal_path.exists() else {}
        rows.append({"trial": index, "status": result["status"], "qualified": qualified,
                     "throughput": result.get("throughput"), "best_throughput": best,
                     "best_gain_percent": (best / baseline["throughput"] - 1) * 100,
                     "candidate_seconds": elapsed,
                     "end_to_end_seconds": elapsed + cost(baseline) + startup_seconds,
                     "route": proposal.get("route"), "config": observation["config"],
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return {"baseline": baseline, "startup_seconds": startup_seconds, "rows": rows}


def at_time(run, seconds, clock):
    gain, throughput = 0., run["baseline"]["throughput"]
    for row in run["rows"]:
        if row[clock] > seconds:
            break
        gain, throughput = row["best_gain_percent"], row["best_throughput"]
    return {"gain_percent": gain, "throughput": throughput}


def mean_gain(run, horizon, clock):
    if horizon <= 0:
        raise ValueError("Positive horizon required")
    elapsed, gain, area = 0., 0., 0.
    for row in run["rows"]:
        end = min(row[clock], horizon)
        area += gain * (end - elapsed)
        elapsed = end
        if row[clock] > horizon:
            break
        gain = row["best_gain_percent"]
    area += gain * (horizon - elapsed)
    return area / horizon


def compare(runs):
    result = {"runs": runs, "comparisons": {}, "devices": 16,
              "kind": "single-seed prospective physics run versus historical random control",
              "limits": ["Cross-time control; baseline normalization cannot remove all environment drift",
                         "Model design followed historical experiments; runtime history is empty",
                         "Four training steps, throughput from steps 2 and 3; not long-run quality evidence",
                         "Best eligible candidate is distinct from controller provisional adoption"]}
    for clock in ("candidate_seconds", "end_to_end_seconds"):
        horizon = min(run["rows"][-1][clock] for run in runs.values())
        result["comparisons"][clock] = {"common_seconds": horizon,
            "common_npu_hours": horizon * 16 / 3600,
            "arms": {name: {"at_common_budget": at_time(run, horizon, clock),
                            "mean_best_gain_percent": mean_gain(run, horizon, clock),
                            "threshold_seconds": {str(q): next((r[clock] for r in run["rows"]
                                if r["best_gain_percent"] >= q), None) for q in (1, 3, 5, 7)}}
                     for name, run in runs.items()}}
    return result


def diagnostics(physics, random, attempts=6):
    baseline = load(physics / "reference.json")
    historical = [load(p) for p in sorted((random / "random").glob("trial-*/observation.json"))]
    old_base = load(random / "reference.json")
    qualified = [r for r in historical if performance_checks(64).evaluate(r["result"], old_base).passed]
    winner = max(qualified, key=lambda r: r["result"]["throughput"])["config"]
    rows, winner_audit = [], []
    for i in range(1, attempts + 1):
        proposal = load(physics / f"proposal-{i:03d}.json")
        selected = next(r for r in proposal["ranking"] if r.get("selected"))
        prediction = selected["prediction"]
        result = load(physics / f"trial-{i:03d}/observation.json")["result"]
        rows.append({"trial": i, "route": proposal["route"], "config": selected["config"],
                     "status": result["status"], "predicted_gain_percent": selected["predicted_gain"] * 100,
                     "actual_gain_percent": (result["throughput"] / baseline["throughput"] - 1) * 100 if result.get("throughput") else None,
                     "predicted_step_seconds": prediction["step_seconds"], "actual_step_seconds": result.get("step_seconds"),
                     "predicted_peak_gib": prediction["peak_gib"], "predicted_upper_peak_gib": prediction["upper_peak_gib"],
                     "actual_peak_gib": result["hbm_gib"], "risk_heuristic": selected["risk_heuristic"],
                     "validation_before": proposal["validation"]})
        old = next((r for r in proposal["ranking"] if r["config"] == winner), None)
        winner_audit.append({"trial": i, "already_tried": old is None,
                            "memory_safe_estimate": old.get("memory_safe_estimate") if old else None,
                            "upper_peak_gib": old.get("prediction", {}).get("upper_peak_gib") if old else None})
    success = [r for r in rows if r["status"] == "ok"]
    errors = {"samples": len(success)}
    if success:
        errors.update(step_mape=statistics.mean(abs(r["predicted_step_seconds"] / r["actual_step_seconds"] - 1) for r in success),
                      baseline_step_mape=statistics.mean(abs(baseline["step_seconds"] / r["actual_step_seconds"] - 1) for r in success),
                      peak_mae_gib=statistics.mean(abs(r["predicted_peak_gib"] - r["actual_peak_gib"]) for r in success))
    return {"trials": rows, "successful_prediction_errors": errors,
            "historical_winner_config": winner, "historical_winner_posthoc_audit": winner_audit,
            "limits": ["Historical winner used only for post-run diagnosis, never fed into the live policy",
                       "OOM peak is censored at capacity and excluded from successful prediction errors"]}


def render(report):
    rows = ["# 物理建模 RSI 与历史随机搜索：收益出现速度", "",
            "单 seed、每组 6 次候选；16 张 NPU。新版重测基线，历史随机组不重跑。",
            "所有 OOM 和失败尝试计入耗时；只有通过工作量、reward、显存检查的实测结果更新最佳值。",
            "最佳收益以各组自己的基线归一化，不将预测或临时采纳当作实测收益。", "",
            "| 组别 | 基线 tokens/s/NPU | 最佳 tokens/s/NPU | 最佳提升 | 合格候选 | 候选耗时 min |",
            "|---|---:|---:|---:|---:|---:|"]
    for name, run in report["runs"].items():
        last = run["rows"][-1]
        rows.append(f"| {name} | {run['baseline']['throughput']:.3f} | {last['best_throughput']:.3f} | "
                    f"{last['best_gain_percent']:.2f}% | {sum(r['qualified'] for r in run['rows'])}/6 | "
                    f"{last['candidate_seconds']/60:.2f} |")
    if "baseline_drift_percent" in report:
        rows += ["", f"新版基线相对历史基线变化：{report['baseline_drift_percent']:+.2f}%。"]
    for clock, title in (("candidate_seconds", "候选搜索成本（含失败，不含基线）"),
                         ("end_to_end_seconds", "完整执行成本（含基线和已记录的启动失败）")):
        summary = report["comparisons"][clock]
        rows += ["", f"## {title}", "",
                 f"共同预算：{summary['common_seconds']/60:.2f} 分钟 / {summary['common_npu_hours']:.3f} NPU·h。",
                 "", "| 组别 | 首次 +3% min | 首次 +5% min | 共同预算最佳提升 | 时间平均最佳提升 |",
                 "|---|---:|---:|---:|---:|"]
        for name, data in summary["arms"].items():
            t = data["threshold_seconds"]
            times = [f"{t[q]/60:.2f}" if t[q] is not None else "未达到" for q in ("3", "5")]
            rows.append(f"| {name} | {' | '.join(times)} | {data['at_common_budget']['gain_percent']:.2f}% | "
                        f"{data['mean_best_gain_percent']:.2f}% |")
    rows += ["", "时间平均最佳提升 = 截至共同预算的最佳收益阶梯曲线面积 / 共同预算。",
             "每次运行完成后才更新曲线；不会把后来找到的赢家收益提前计入。", "",
             "## 逐轮结果", "",
             "| 组别 | 轮次 | 状态 | 合格 | 实测吞吐 | 累计候选 min | 当前最佳提升 | 选择路径 |",
             "|---|---:|---|---|---:|---:|---:|---|"]
    for name, run in report["runs"].items():
        for r in run["rows"]:
            rate = f"{r['throughput']:.3f}" if r['throughput'] is not None else "—"
            rows.append(f"| {name} | {r['trial']} | {r['status']} | {r['qualified']} | {rate} | "
                        f"{r['candidate_seconds']/60:.2f} | {r['best_gain_percent']:.2f}% | {r['route'] or '—'} |")
    rows += ["", "## 边界", "", "- 跨时段历史对照；重测基线只能部分校正环境漂移。",
             "- 物理模型在历史实验之后开发；运行时没有导入历史候选，但不能称为对开发过程完全盲测。",
             "- 单 seed 的结果仅为探索性证据，不证明普遍优于随机搜索。",
             "- 耗时统计为训练执行、启动和清理成本；不包含控制器建模、哈希和报告生成开销。",
             "- 本报告比较所有合格候选的最佳值；controller 的逐轮 +3% 临时采纳是另一指标。"]
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random", required=True, type=Path)
    parser.add_argument("--physics", required=True, type=Path)
    parser.add_argument("--startup-failure", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    complete = load(args.physics / "complete.json")
    if not complete.get("complete") or not complete.get("integrity"):
        raise ValueError("Physics run is incomplete or unverified")
    protocol = load(args.physics / "protocol.json")
    old = load(args.random / "protocol.json")
    if protocol["history"] or protocol["space"] != old["space"] or protocol["seed"] != old["seed"]:
        raise ValueError("Expected empty history, identical space and seed")
    startup = cost(load(args.startup_failure)["result"]) if args.startup_failure else 0
    report = compare({"random": trajectory(args.random, "random"),
                      "physics": trajectory(args.physics, startup_seconds=startup)})
    report["baseline_drift_percent"] = (report["runs"]["physics"]["baseline"]["throughput"] /
                                        report["runs"]["random"]["baseline"]["throughput"] - 1) * 100
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "comparison.md").write_text(render(report), encoding="utf-8")
    if all((args.physics / f"proposal-{i:03d}.json").exists() for i in range(1, 7)):
        (args.output / "prediction-diagnostics.json").write_text(
            json.dumps(diagnostics(args.physics, args.random), indent=2) + "\n", encoding="utf-8")
    with (args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["arm"] + list(report["runs"]["random"]["rows"][0]))
        writer.writeheader()
        for name, run in report["runs"].items():
            writer.writerows({**row, "arm": name, "config": json.dumps(row["config"], sort_keys=True)} for row in run["rows"])


if __name__ == "__main__":
    main()
