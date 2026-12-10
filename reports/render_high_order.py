"""Render the frozen live report, including ALL attempted configurations."""

import argparse
import csv
import json
from pathlib import Path


def render(report, evidence=None):
    base = report["baseline"]
    lines = ["# 高阶 RSI 与随机搜索：真机结果", "",
             f"版本 `{report['version']}`；搜索 seed `{report['seed']}`；完整结束：`{report['complete']}`。", "",
             f"共同新基线 **{base['throughput']:.3f} tokens/s/NPU**，采样 HBM **{base['hbm_gib']:.2f} GiB**。",
             "Qwen3.5-35B-A3B / geo3k；算法、数据、所有 batch、长度和训练代码固定，16 NPU 串行交错运行。两组各自冷启动，不共享候选结果，不导入历史赢家。", "",
             "| 策略 | 尝试 | 最佳合格吞吐 | 相对基线 | 首次有效配置 | OOM | NPU·小时 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, r in report["results"].items():
        first = r["first_effective_trial"] or "未找到"
        lines.append(f"| {mode} | {r['trials']} | {r['best_throughput']:.3f} | {r['best_gain']:+.2%} | {first} | {r['oom_fraction']:.1%} | {r['device_seconds']/3600:.3f} |")
    lines += ["", "完整候选可下载为 [CSV](high-order-trials.csv)。吞吐单位均为 tokens/s/NPU，显存为设备采样峰值。"]
    delta = report["gain_difference_at_common_compute"]
    lines += ["", f"主要终点：共同实际算力截面 **{report['common_npu_hours']:.3f} NPU·小时**，高阶减随机的基线归一化收益差 **{100*delta:+.2f} 个百分点**。",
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
    unknown_oom = [f"{mode}/{i}" for mode, summary in report["results"].items()
                   for i, row in enumerate(summary["observations"], 1)
                   if row["result"]["status"] == "oom" and row["result"].get("oom_stage", "unknown") == "unknown"]
    if unknown_oom:
        lines += ["", "本轮自动分类器未确认 OOM 阶段的候选：" + ", ".join(unknown_oom) +
                  "。它们只进入软风险估计，未建立阶段硬边界；保留原始分类，不事后修改策略历史。"]
    if evidence is not None:
        lines += ["", "## 每轮实际选用的模型", "",
                  "阶数由当前已观测数据选择；影子模型不影响随机组的配置选择。", "",
                  "| 策略/次序 | 训练记录数（含基线） | 最高阶数 | 数值核尺度 | 正则 | 选择路径 |",
                  "|---|---:|---:|---:|---:|---|"]
        for mode, summary in report["results"].items():
            for i, _ in enumerate(summary["observations"], 1):
                proposal = json.loads((evidence / mode / f"proposal-{i:03d}.json").read_text())
                model = proposal["model"]
                lines.append(f"| {mode}/{i} | {model['training_rows']} | {model['order']} | "
                             f"{model['lengthscale']} | {model['ridge']} | {proposal['route']} |")
        high = report["results"]["high_order"]["observations"]
        successful = [(i, r) for i, r in enumerate(high, 1) if r["result"]["status"] == "ok" and r["result"]["gain"] > 0]
        if successful:
            i, _ = max(successful, key=lambda pair: pair[1]["result"]["gain"])
            proposal = json.loads((evidence / "high_order" / f"proposal-{i:03d}.json").read_text())
            lines += ["", f"高阶组最佳配置来自第 {i} 次，选择路径为 `{proposal['route']}`，当时模型最高阶数为 {proposal['model']['order']}。"]
            if proposal["route"] == "epsilon_feasible":
                lines += ["因此该赢家来自保留的随机探索，不能归因于高阶模型的收益排序。"]
        total = report["integrity"]["baseline_seconds"] + sum(report["integrity"]["candidate_seconds"].values())
        lines += ["", f"基线及全部候选合计 **{total/3600:.3f} 小时**、**{total*16/3600:.3f} NPU·小时**；不含探针与控制器间隙。",
                  "", "原始证据包含协议、源码指纹、运行前预测、配置、训练日志、逐步指标与显存摘要；独立核验结果见 `high-order-evidence/independent-verification.json`。"]
    lines += ["", "## 最佳候选的分阶段耗时", "",
              "取第 2–3 步的均值，单位秒；这些阶段不覆盖完整 step，不能直接相加当作总时间。", "",
              "| 对象 | rollout | actor update | old log-prob | ref | HBM GiB | reward |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    phase_rows = [("基线", base)]
    for mode, summary in report['results'].items():
        usable = [(i, r['result']) for i, r in enumerate(summary['observations'], 1)
                  if r['result']['status']=='ok' and r['result']['gain'] > 0]
        if usable:
            i, best = max(usable, key=lambda pair: pair[1]['gain'])
            phase_rows.append((f'{mode}/{i}', best))
    for name, result in phase_rows:
        phases = result['phases']
        values = ' | '.join(f'{phases[p]:.3f}' for p in ('gen','update_actor','old_log_prob','ref'))
        lines.append(f"| {name} | {values} | {result['hbm_gib']:.3f} | {result['reward']:.5f} |")
    return "\n".join(lines)+"\n"


def export_csv(report, evidence, output):
    fields = ['policy', 'trial', 'param_offload', 'kv_budget', 'recompute_method', 'recompute_layers',
              'rollout_tp', 'status', 'throughput_tokens_s_npu', 'gain_percent', 'hbm_gib', 'reward',
              'tokens', 'elapsed_seconds', 'npu_hours', 'predicted_gain_percent', 'model_order',
              'selection_route', 'oom_stage']
    with output.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for mode, summary in report['results'].items():
            for i, row in enumerate(summary['observations'], 1):
                c, r = row['config'], row['result']
                p = 'actor_rollout_ref.'
                proposal = json.loads((evidence / mode / f'proposal-{i:03d}.json').read_text()) if evidence else {}
                writer.writerow(dict(policy=mode, trial=i,
                    param_offload=c[p+'actor.megatron.param_offload'], kv_budget=c[p+'rollout.gpu_memory_utilization'],
                    recompute_method=c[p+'actor.megatron.override_transformer_config.recompute_method'],
                    recompute_layers=c[p+'actor.megatron.override_transformer_config.recompute_num_layers'],
                    rollout_tp=c[p+'rollout.tensor_model_parallel_size'], status=r['status'],
                    throughput_tokens_s_npu=r.get('throughput', ''),
                    gain_percent=100*(r['throughput']/report['baseline']['throughput']-1) if r['status']=='ok' else '',
                    hbm_gib=r.get('hbm_gib', ''), reward=r.get('reward', ''), tokens=r.get('tokens', ''),
                    elapsed_seconds=r['elapsed_seconds'], npu_hours=r['elapsed_seconds']*16/3600,
                    predicted_gain_percent=100*row['forecast']['predicted_gain'],
                    model_order=proposal.get('model', {}).get('order', ''), selection_route=proposal.get('route', ''),
                    oom_stage=r.get('oom_stage', '')))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--evidence", type=Path, help="Campaign directory with sealed proposal files")
    cli.add_argument("--csv", type=Path, help="Export all attempted candidates for spreadsheet analysis")
    args = cli.parse_args()
    args.output.write_text(render(json.loads(args.report.read_text()), args.evidence), encoding="utf-8")
    if args.csv:
        export_csv(json.loads(args.report.read_text()), args.evidence, args.csv)
