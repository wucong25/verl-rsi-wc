"""Compare a prospectively recorded warm campaign with historical controls.

Inherited measurements never enter the new trajectory. Early stops require a
verification receipt; otherwise six completed attempts are required. Initial
history must match exactly. This is not a paired ablation.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from scripts.compare_search_runs import compare, cost, diagnostics, load, trajectory


def build(warm, physics, random, history, physics_startup_failure=None, verification=None):
    protocol = load(warm / "protocol.json")
    initial = load(history)
    if not initial["records"] or initial["task_id"] != protocol["task_id"]:
        raise ValueError("Missing or incompatible warm history")
    if initial["records"] != protocol["history"]:
        raise ValueError("Warm history differs from frozen protocol")
    warm_complete = load(warm / "complete.json")
    attempts = warm_complete["attempts"]
    early = not warm_complete["complete"]
    if early:
        if verification is None:
            raise ValueError("Early stop requires independent verification")
        verified = load(verification)
        from rsi.core.identity import fingerprint
        if not (verified.get("verified") and verified.get("campaign_complete") is False
                and verified.get("attempts") == attempts
                and verified.get("protocol_sha256") == fingerprint(protocol)
                and verified.get("stop") == warm_complete["stop"] == "needs_memory_measurement_or_smaller_candidates"):
            raise ValueError("Early-stop verification mismatch")
    for root in ((physics,) if early else (warm, physics)):
        complete = load(root / "complete.json")
        if not complete["complete"] or not complete["integrity"] or complete["attempts"] != 6:
            raise ValueError("Expected six verified completed attempts")
    previous = load(physics / "protocol.json")
    random_protocol = load(random / "protocol.json")
    if any(protocol[k] != random_protocol[k] for k in ("space", "seed")):
        raise ValueError("Random control space or seed differs")
    if previous["history"]:
        raise ValueError("Historical physics control must be cold")
    for field in ("context", "space", "seed", "base"):
        if protocol[field] != previous[field]:
            raise ValueError(f"Physics protocol mismatch: {field}")
    inherited = [{"config": r["config"], "result": r["result"]} for r in initial["records"]]
    original = [load(p) for p in sorted(physics.glob("trial-*/observation.json"))]
    if inherited != [{"config": r["config"], "result": r["result"]} for r in original]:
        raise ValueError("Initial history must contain exactly the historical physics observations")
    startup_path = physics_startup_failure or physics.parent / "startup-failure/reference.json"
    startup_seconds = cost(load(startup_path)) if startup_path.exists() else 0
    if not warm_complete["integrity"] or not 0 < attempts <= 6:
        raise ValueError("Invalid warm campaign")
    runs = {"warm_evolved": trajectory(warm, expected_attempts=attempts), "cold_physics": trajectory(physics, startup_seconds=startup_seconds),
            "historical_random": trajectory(random, "random")}
    report = compare(runs)
    report["kind"] = "single-seed warm exploration versus historical cold controls"
    report["warm_completion"] = warm_complete
    report["limits"] = [
        "Cross-time and warm/cold-start differences; not a causal model-evolution ablation",
        "Only new observations count towards warm-arm improvement and execution cost",
        "Warm arm benefits from six prior trials; historical acquisition cost is reported separately",
        "Four training steps; throughput from steps 2 and 3, not long-run quality evidence",
        "Model predictions and inherited winners are not new measured gains",
        "Single seed and no replicated timings; small gains may be timing noise",
    ]
    report["history"] = {"records": len(initial["records"]),
        "sha256": hashlib.sha256(history.read_bytes()).hexdigest(),
        "prior_candidate_seconds": sum(r["result"]["elapsed_seconds"] for r in initial["records"]),
        "prior_campaign_seconds": load(physics / "complete.json")["seconds"]}
    report["prospective_diagnostics"] = diagnostics(warm, random, attempts)
    report["baseline_drift_percent"] = {
        name: (runs["warm_evolved"]["baseline"]["throughput"] / run["baseline"]["throughput"] - 1) * 100
        for name, run in runs.items() if name != "warm_evolved"}
    return report


def render(report):
    lines = ["# 反馈自进化模型：热启动真机探索", "",
             f"单 seed，热启动预算 6 次，实际执行 {len(report['runs']['warm_evolved']['rows'])} 次；对照历史冷启动物理模型与随机搜索。",
             f"本轮结束状态：`{report['warm_completion']['stop']}`；完整完成预算：`{report['warm_completion']['complete']}`。",
             "Qwen3.5-35B-A3B / geo3k / 16 NPU；每次 4 步，吞吐统计第 2、3 步。",
             "新实验重新测量基线，历史反馈只用于搜索，不计入本轮收益。", "",
             "| 组别 | 基线 tokens/s/NPU | 新测最佳 tokens/s/NPU | 提升 | 合格候选 | 执行耗时 min（含基线、失败） |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, run in report["runs"].items():
        last = run["rows"][-1]
        lines.append(f"| {name} | {run['baseline']['throughput']:.3f} | {last['best_throughput']:.3f} | "
                     f"{last['best_gain_percent']:.2f}% | {sum(r['qualified'] for r in run['rows'])}/{len(run['rows'])} | "
                     f"{last['end_to_end_seconds']/60:.2f} |")
    lines += ["", "## 新实验逐轮结果", "",
              "| 轮次 | 状态 | 合格 | 实测吞吐 | 本轮收益 | 预测/实测步时 s | 预测/实测峰值 GiB | 显存上界 GiB | 选择路径 |",
              "|---|---|---|---:|---:|---|---|---:|---|"]
    for row, diag in zip(report["runs"]["warm_evolved"]["rows"], report["prospective_diagnostics"]["trials"]):
        def fmt(value):
            return f"{value:.3f}" if value is not None else "—"
        lines.append(f"| {row['trial']} | {row['status']} | {row['qualified']} | {fmt(row['throughput'])} | "
                     f"{fmt(diag['actual_gain_percent'])}% | {fmt(diag['predicted_step_seconds'])}/{fmt(diag['actual_step_seconds'])} | "
                     f"{fmt(diag['predicted_peak_gib'])}/{fmt(diag['actual_peak_gib'])} | "
                     f"{diag['predicted_upper_peak_gib']:.3f} | {row['route']} |")
    lines += ["", "OOM 峰值是容量约束下的观测，不是真实显存需求；不参与成功样本预测误差。",
              "", "## 相同执行预算下的收益速度", ""]
    for clock, summary in report["comparisons"].items():
        lines += [f"### {clock}", "", f"共同预算：{summary['common_seconds']/60:.2f} 分钟。", "",
                  "| 组别 | 首次 +3% min | 首次 +5% min | 共同预算最佳提升 | 时间平均最佳提升 |",
                  "|---|---:|---:|---:|---:|"]
        for name, data in summary["arms"].items():
            times = [f"{data['threshold_seconds'][q]/60:.2f}" if data['threshold_seconds'][q] is not None else "未达到" for q in ("3", "5")]
            lines.append(f"| {name} | {' | '.join(times)} | {data['at_common_budget']['gain_percent']:.2f}% | {data['mean_best_gain_percent']:.2f}% |")
    errors = report["prospective_diagnostics"]["successful_prediction_errors"]
    lines += ["", "## 预测误差", "", "仅计算预测提交之后得到的成功候选结果：", "", "```json",
              json.dumps(errors, indent=2), "```", "", "## 成本与结论边界", "",
              f"热启动额外使用 {report['history']['records']} 条历史反馈，获取这些反馈的原训练执行成本为 "
              f"{report['history']['prior_campaign_seconds']/60:.2f} 分钟；本轮曲线没有将该成本重复计入。",
              "因此本轮是已有知识条件下的追加探索效率，不是从零获取知识的总成本对照。", "",
              "- 历史对照存在跨时段与冷热启动差异，不能据此归因自进化机制的独立收益。",
              "- 单 seed、短训练且没有重复计时；小幅收益可能来自计时波动。",
              "- 时间平均最佳提升为最佳收益阶梯曲线面积除以共同预算；结果完成后才更新曲线。",
              "- 执行耗时含基线、启动、失败与清理；不含控制器建模、哈希与报告生成开销。",
              "- 预测精度、搜索收益、控制器临时采纳是不同指标；未进行长期训练或 holdout 发布验证。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("warm", "physics", "random", "history", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--physics-startup-failure", type=Path)
    parser.add_argument("--verification", type=Path, help="Required for a verified early policy stop")
    args = parser.parse_args()
    if args.physics_startup_failure and not args.physics_startup_failure.is_file():
        parser.error("Startup failure reference does not exist")
    report = build(args.warm, args.physics, args.random, args.history, args.physics_startup_failure, args.verification)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (args.output / "README.md").write_text(render(report), encoding="utf-8")
    rows = [dict(arm=name, **row) for name, run in report["runs"].items() for row in run["rows"]]
    with (args.output / "trials.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(dict(row, config=json.dumps(row["config"], sort_keys=True)) for row in rows)


if __name__ == "__main__":
    main()
