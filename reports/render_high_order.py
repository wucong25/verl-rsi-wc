"""Render the frozen live report, including ALL attempted configurations."""

import argparse
import json
from pathlib import Path


def render(report):
    base = report["baseline"]
    lines = ["# 高阶 RSI 与随机搜索：真机结果", "",
             f"版本 `{report['version']}`；搜索 seed `{report['seed']}`；完整结束：`{report['complete']}`。", "",
             f"共同新基线 **{base['throughput']:.3f} tokens/s/NPU**，采样 HBM **{base['hbm_gib']:.2f} GiB**。",
             "算法、数据、所有 batch、长度和训练代码固定，16 NPU 串行交错运行。两组各自冷启动，不共享候选结果，不导入历史赢家。", "",
             "| 策略 | 尝试 | 最佳合格吞吐 | 相对基线 | 首次有效配置 | OOM | NPU·小时 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, r in report["results"].items():
        first = r["first_effective_trial"] or "未找到"
        lines.append(f"| {mode} | {r['trials']} | {r['best_throughput']:.3f} | {r['best_gain']:+.2%} | {first} | {r['oom_fraction']:.1%} | {r['device_seconds']/3600:.3f} |")
    delta = report["gain_difference_at_common_compute"]
    lines += ["", f"主要终点：共同实际算力截面 **{report['common_npu_hours']:.3f} NPU·小时**，高阶减随机的基线归一化收益差 **{delta:+.2%}**。",
              "本次高阶策略在该截面胜出，但单 seed 不构成统计显著优势证明。" if delta > 0 else
              "本次主要终点未显示高阶策略优于随机搜索；不更改预算、候选或评分来改变本轮结论。",
              "", "## 全部候选", "",
              "参数依次为：参数卸载 / KV 预算 / 重计算 / rollout TP。收益预测为运行前保存值，OOM 不伪造吞吐。", "",
              "| 策略/次序 | 参数 | 状态 | 预测收益 | 实际收益 | tokens/s/NPU | HBM GiB | reward | 耗时 s |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    def number(row, field):
        value = row.get(field)
        return f"{value:.3f}" if isinstance(value, (int, float)) else "—"
    for mode, summary in report["results"].items():
        for i, row in enumerate(summary["observations"], 1):
            c, r, f = row["config"], row["result"], row["forecast"]
            prefix = "actor_rollout_ref."
            label = (f"{c[prefix+'actor.megatron.param_offload']} / {c[prefix+'rollout.gpu_memory_utilization']} / "
                     f"{c[prefix+'actor.megatron.override_transformer_config.recompute_method']}"
                     f"{c[prefix+'actor.megatron.override_transformer_config.recompute_num_layers']} / "
                     f"{c[prefix+'rollout.tensor_model_parallel_size']}")
            gain = f"{r['throughput']/base['throughput']-1:+.2%}" if r["status"] == "ok" else "—"
            lines.append(f"| {mode}/{i} | {label} | {r['status']} | {f['predicted_gain']:+.2%} | {gain} | "
                         f"{number(r,'throughput')} | {number(r,'hbm_gib')} | {number(r,'reward')} | {r['elapsed_seconds']:.1f} |")
    lines += ["", "实际收益列为原始吞吐比例；若工作量、reward 或 HBM 门槛不合格，模型训练目标记为 -25%，该配置不能入选。", "",
              "## 前瞻预测诊断", "", "MAE 单位为收益百分点；只在成功运行、有实测目标的候选上计算。", "",
              "| 策略 | 子集 | 有效预测数 | 高阶模型 MAE | 恒零预测 MAE | 观测均值 MAE |",
              "|---|---|---:|---:|---:|---:|"]
    for mode, summary in report["results"].items():
        for subset in ("all_completed", "after_three_observations"):
            r = summary["predictions"][subset]
            values = [f"{100*r[name+'_mae']:.3f}" if r["count"] else "—"
                      for name in ("predicted_gain", "baseline_gain", "observed_mean_gain")]
            lines.append(f"| {mode} | {subset} | {r['count']} | {' | '.join(values)} |")
    lines += ["", "随机组的影子预测模型只读取随机组自己的历史，不影响其抽样。两组成功配置分布不同，不能直接把两组 MAE 的差当作模型优劣。必须在同一组预测目标上对比恒零/观测均值基线。", "",
              "## 口径与限制", "",
              "- 基线和候选的启动、测量、失败成本均记录；共同基线单独计一次。探针与控制器开销另披露。",
              "- 同一硬件/模型不能证明硬件特征迁移效果，也没有独立物理特征或高阶交互消融。",
              "- 主要终点在运行前冻结；不按六次尝试与实际算力两个口径中更好看的一个挑结论。",
              "- 四步训练只用第 2–3 步计算吞吐；reward 门槛不替代长期收敛/独立质量评估。",
              "- 单个搜索 seed 是探索性证据，不生成显著性或跨任务泛化结论。", "",
              "模型与协议见 [高阶模型说明](high-order-model.md)。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.write_text(render(json.loads(args.report.read_text())), encoding="utf-8")
