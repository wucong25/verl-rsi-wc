"""Summarize live search campaigns without converting replay into hardware evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

from rsi.search.baseline import eligible, fingerprint, summarize, write
from rsi.plugins.targets.verl.qwen35 import ACTOR, POLICIES, ROLLOUT, TRANSFORMER


def bootstrap_delta(values, seed=17, repeats=2000):
    if len(values) < 3:
        return None
    rng = random.Random(seed)
    estimates = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(repeats))
    return [estimates[int(.025 * repeats)], estimates[int(.975 * repeats)]]


def read_campaign(directory):
    protocol = json.loads((directory / "protocol.json").read_text())
    baseline = json.loads((directory / "reference.json").read_text())
    completion = (json.loads((directory / "complete.json").read_text())
                  if (directory / "complete.json").exists() else {})
    result = {"seed": protocol["seed"], "baseline": baseline,
              "policy_version": protocol.get("policy_version", "v1"),
              "protocol_fingerprint": fingerprint({k: v for k, v in protocol.items()
                                                    if k not in ("seed", "baseline")}),
              "complete": (completion.get("complete") is True and completion.get("source_unchanged") is True
                           and completion.get("search_unchanged") is True),
              "budget_device_seconds": protocol["device_seconds_cap"],
              "baseline_device_seconds": baseline["elapsed_seconds"] * 16,
              "policies": {}}
    for mode in POLICIES:
        rows = [json.loads(p.read_text()) for p in sorted((directory / mode).glob("trial-*/observation.json"))]
        configs = [fingerprint(row["config"]) for row in rows]
        space = {fingerprint(config) for config in protocol["space"]}
        if len(set(configs)) != len(configs) or not set(configs) <= space:
            raise ValueError(f"Duplicate or out-of-space observations: {mode}")
        if len(rows) > protocol["trials"]:
            raise ValueError(f"Observation count exceeds protocol: {mode}")
        summary = summarize(rows, baseline, 64, 16)
        expected = min(protocol["trials"], len(space))
        if (result["complete"] and len(rows) < expected
                and summary["device_seconds"] < protocol["device_seconds_cap"]):
            # Exhaustion is legitimate only if the saved terminal ranking shows
            # every remaining candidate blocked; independently reconstruct below.
            from rsi.search.interactions import PolicyV2, VERSION
            terminal = directory / mode / "exhausted.json"
            if protocol.get("policy_version") != VERSION or not terminal.exists():
                raise ValueError(f"Completion marker has missing observations: {mode}")
            history_path = directory / "experience-input.json"
            if hashlib.sha256(history_path.read_bytes()).hexdigest() != protocol["experience_sha256"]:
                raise ValueError("Exhaustion input experience hash mismatch")
            original = json.loads(history_path.read_text())["observations"]
            from rsi.plugins.targets.verl.qwen35 import BASE
            engine = PolicyV2(mode, protocol["space"], BASE, protocol["task"], protocol["seed"], original)
            for row in rows:
                chosen, _ = engine.propose(baseline)
                if chosen != row["config"]:
                    raise ValueError(f"Exhaustion replay mismatch: {mode}")
                engine.observe(chosen, row["result"])
            chosen, ranking = engine.propose(baseline)
            saved = json.loads(terminal.read_text())
            if chosen is not None or saved.get("ranking") != ranking or saved.get("observations") != len(rows):
                raise ValueError(f"Unverified exhaustion: {mode}")
        elapsed = 0
        best = baseline["throughput"]
        curve = []
        for i, row in enumerate(rows):
            elapsed += row["result"]["elapsed_seconds"] * 16
            if eligible(row["result"], baseline, 64):
                best = max(best, row["result"]["throughput"])
            curve.append({"trial": i + 1, "device_seconds": elapsed, "best_throughput": best})
        result["policies"][mode] = summary | {"curve": curve, "observations": rows}
    horizon = min(row["device_seconds"] for row in result["policies"].values())
    result["common_consumed_device_seconds"] = horizon
    result["best_at_common_compute"] = {
        mode: max([baseline["throughput"]] + [point["best_throughput"] for point in row["curve"]
                                             if point["device_seconds"] <= horizon])
        for mode, row in result["policies"].items()}
    return result


def aggregate(campaigns):
    if not campaigns or any(not c["complete"] for c in campaigns):
        raise ValueError("Only completed campaigns can enter the final comparison")
    if len({c["protocol_fingerprint"] for c in campaigns}) != 1:
        raise ValueError("Campaign protocols/budgets differ")
    seen = [c["seed"] for c in campaigns]
    if len(set(seen)) != len(seen):
        raise ValueError("Duplicate search seeds are not independent replicates")
    comparisons = {}
    for mode in ("rsi", "rsi-memory"):
        for control in ("random", "fixed"):
            deltas = [c["policies"][mode]["best_gain"] - c["policies"][control]["best_gain"]
                      for c in campaigns]
            comparisons[f"{mode}_minus_{control}"] = {
                "mean_gain_delta": statistics.mean(deltas),
                "paired_bootstrap_95pct": bootstrap_delta(deltas),
                "search_seeds": len(deltas)}
    return {"campaigns": campaigns, "comparisons": comparisons,
            "limits": ["One search seed is exploratory, not statistical proof of superiority",
                       "Warm memory contains the same task's historical winner; this tests reuse, not new-task transfer",
                       "Allocated trial/time caps are equal; report realized compute separately",
                       "Baseline preparation and historical learning costs are separate shared/sunk costs",
                       "Four-step training reward guard is not a convergence or held-out accuracy guarantee"]}


def markdown(report):
    versions = ", ".join(sorted({c.get("policy_version", "v1") for c in report["campaigns"]}))
    lines = ["# 搜索策略实测对照", "", "由 observation.json 生成；吞吐单位为 tokens/s/NPU。",
             f"策略版本：{versions}。", "",
             "| seed | 策略 | 实验数 | 最佳吞吐 | 相对新基线 | 首次有效配置 | OOM 比例 | 实际 NPU·小时 |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for campaign in report["campaigns"]:
        for mode, row in campaign["policies"].items():
            first = row["first_effective_trial"] or "未找到"
            lines.append(f"| {campaign['seed']} | {mode} | {row['trials']} | {row['best_throughput']:.3f} | "
                         f"{row['best_gain']:+.2%} | {first} | {row['oom_fraction']:.1%} | "
                         f"{row['device_seconds'] / 3600:.3f} |")
    lines += ["", "## 每次实验", "",
              "参数列依次为：参数卸载 / KV 预算 / 重计算 / rollout TP。", "",
              "| seed | 策略/序号 | 参数 | 状态 | 吞吐 | HBM GiB | reward | 实际秒数 |",
              "|---|---|---|---|---:|---:|---:|---:|"]

    def number(row, field):
        value = row.get(field)
        return f"{value:.3f}" if isinstance(value, (int, float)) else "—"

    for campaign in report["campaigns"]:
        base = campaign["baseline"]
        lines.append(f"| {campaign['seed']} | baseline | True / 0.6 / uniform1 / 8 | ok | "
                     f"{number(base, 'throughput')} | {number(base, 'hbm_gib')} | "
                     f"{number(base, 'reward')} | {number(base, 'elapsed_seconds')} |")
        for mode, summary in campaign["policies"].items():
            for index, row in enumerate(summary["observations"], 1):
                c, r = row["config"], row["result"]
                label = (f"{c[ACTOR + 'param_offload']} / {c[ROLLOUT + 'gpu_memory_utilization']} / "
                         f"{c[TRANSFORMER + 'recompute_method']}{c[TRANSFORMER + 'recompute_num_layers']} / "
                         f"{c[ROLLOUT + 'tensor_model_parallel_size']}")
                lines.append(f"| {campaign['seed']} | {mode}/{index} | {label} | {r['status']} | "
                             f"{number(r, 'throughput')} | {number(r, 'hbm_gib')} | "
                             f"{number(r, 'reward')} | {number(r, 'elapsed_seconds')} |")
    lines += ["", "只有满足 token 工作量 ±5%、训练 reward 降幅 ≤0.03、物理显存 ≤64GiB 且无 OOM 的配置，"
              "才计入最佳吞吐。最佳值包含可保留的共同基线；0% 表示没有合格候选超过基线，"
              "不表示测得了持平的新配置。有效配置另外要求吞吐提高至少 3%。", "",
              "以上是等实验次数和等算力**上限**对照，实际消耗另列；历史经验成本未包含在新实验预算内。"
              "同任务经验复用不等于跨模型或跨硬件迁移。单个搜索 seed 不足以证明统计显著优势。", ""]
    lines += ["## 相同实际算力截面对照", "",
              "以各组实际消耗的最小值为共同截面，只计入该时点前已完成的实验结果；共同基线成本不重复计入。", "",
              "| seed | 共同 NPU·小时 | random | fixed | rsi | rsi-memory |",
              "|---|---:|---:|---:|---:|---:|"]
    for campaign in report["campaigns"]:
        scores = " | ".join(f"{campaign['best_at_common_compute'][p]:.3f}" for p in POLICIES)
        lines.append(f"| {campaign['seed']} | {campaign['common_consumed_device_seconds'] / 3600:.3f} | {scores} |")
    lines += ["", "## 算力成本口径", "",
              "| seed | 每组预算上限 NPU·小时 | 四组实际合计 NPU·小时 | 共同基线 NPU·小时 |",
              "|---|---:|---:|---:|"]
    for campaign in report["campaigns"]:
        total = sum(row["device_seconds"] for row in campaign["policies"].values())
        lines.append(f"| {campaign['seed']} | {campaign['budget_device_seconds'] / 3600:.3f} | "
                     f"{total / 3600:.3f} | {campaign['baseline_device_seconds'] / 3600:.3f} |")
    lines += ["", "实际成本按整次尝试的墙钟时间 × 16 个 NPU 计入，包含启动、测量与失败；"
              "这是设备占用预算，不是芯片活跃时间或能耗。共同基线另计一次。"
              "历史学习成本不在该表内，不能据此声称经验组的全生命周期成本更低。"]
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = aggregate([read_campaign(path) for path in args.campaign])
    write(args.output.with_suffix(".json"), report)
    args.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")


if __name__ == "__main__":
    main()
