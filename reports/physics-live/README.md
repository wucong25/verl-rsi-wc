# 物理建模 RSI：6 轮真机验证

**按预设的 ≥3% 有效收益目标，历史随机搜索更快，最终收益也更高。** 新版物理 RSI 较早找到小幅收益，但本轮未超过 +3%。这是单 seed 的跨时段对照，不能据此推断所有任务或 seed 的优劣。

| 指标 | 历史随机搜索 | 新版物理 RSI |
|---|---:|---:|
| 基线吞吐（tokens/s/NPU） | 132.961 | 133.860 |
| 6 轮最佳吞吐（tokens/s/NPU） | 142.314 | 136.303 |
| 相对各自基线的最佳提升 | **+7.03%** | **+1.82%** |
| 首次达到 +1% 的候选累计耗时 | 69.89 min（第 4 轮） | **48.36 min（第 3 轮）** |
| 首次达到 +3% / +5% | **69.89 min** | 未达到 |
| 6 轮总候选耗时，含失败 | 98.71 min | 108.02 min |
| 共同预算 98.71 min 下的时间平均最佳提升 | **2.05%** | 0.93% |
| 成功 / OOM | 4 / 2 | 5 / 1 |

基线漂移为 **+0.68%**，因此收益按各自基线归一化，同时保留绝对吞吐。完整执行成本还包含基线和一次训练启动前的配置审计失败：随机组达到 +3% 用时 **89.65 min**，物理组仍未达到。新版本次总执行成本约 **127.98 min / 34.13 NPU·h**。

## 实验口径

- 2026-12-10，seed `20261210`，16 NPU，Qwen3.5-35B-A3B / geo3k；训练代码、启动脚本、23 种候选组合与历史实验一致。
- 新跑 1 次基线和 6 次候选；每次 4 个训练 step，取第 2、3 步计算吞吐；不导入历史候选反馈，不追加失败后的候选名额。
- 冻结源码提交 `6597795`，每次超时 1,500 秒，总执行预算 10,800 秒。首次因控制进程 Python 路径污染训练环境而被审计拒绝，未开始训练；18.75 秒记录保留并扣除预算，恢复历史环境后使用新目录运行。
- 质量门槛：token 工作量相对基线 ±5%、reward 下降 ≤0.03、物理 HBM ≤64 GiB。所有成功候选均通过这些门槛，但最佳 +1.82% 未通过 controller 的 +3% 临时采纳门槛，最终仍保留基线。
- 统计中的最佳值在每个候选完成时更新；失败也消耗时间。时间平均最佳提升为最佳收益阶梯曲线面积除以共同预算，避免将后面找到的收益提前记账。

## 这次为什么没有追上随机搜索

**最佳候选这次由模型排序选中。** 第 3 轮走 `physics_cost_rank`，配置为 actor 参数常驻、rollout 显存预算 0.4、uniform 重计算、rollout TP8；预测 +4.98%，实测 +1.82%。因此“最佳结果仅来自随机探索”的问题在这一次运行中改变了，但尚未转化成更大的收益。

1. **显存低估仍造成一次失败。** 第 1 轮的预测峰值为 58.61 GiB、上界 61.61 GiB，风险启发式为 0，实测仍 OOM，浪费 8.76 分钟。OOM 时记录的 63.82 GiB 是容量限制下的观测，不是真实需求。
2. **耗时预测未优于简单基线。** 5 个成功候选的运行前 step 预测 MAPE 为 **5.68%**，固定使用本轮基线 step 时间的 MAPE 为 **2.52%**；峰值显存 MAE 为 **6.08 GiB**。这是成功样本条件下的误差，不能将 OOM 当作没有误差。
3. **模型回退后没有找到更高收益。** 获得 3 个成功观测后，预测验证未通过，第 5、6 轮按既定规则走 `prediction_failed_coverage`；覆盖探索扩大了样本范围，但两轮均未超过第 3 轮。
4. **显存不确定度也排除了历史好配置。** 事后检查发现，历史随机赢家在第 4–6 轮的预测显存上界约 66.88–66.89 GiB，被可行性门槛排除。该组合本轮未实测，不能据历史结果断言它本轮一定安全；这说明共享残差和不确定度的校准值得优先检查。

以上诊断没有用于修改本轮策略或重选候选。模型在历史实验之后开发，因此虽然本轮运行时没有导入旧候选，仍不能称为对开发过程完全盲测。

## 数据、验证与复现

- [完整 12 行对照表与两种计时口径](comparison.md)、[机器可读结果](comparison.json)、[CSV](trials.csv)。
- [逐轮预测误差、门控和历史赢家事后检查](prediction-diagnostics.json)。
- [7 次运行的原始指标与配置核验](independent-verification.json)、[实验协议](comparison-protocol.json)、[完成记录](complete.json)、[启动失败记录](startup-failure.json)。
- [原始证据归档](raw-evidence.tar.gz)及 [SHA256](raw-evidence.sha256)。归档包含 `physics/` 的原始指标、日志、配置、提案和裁决，`startup-failure/` 及 `control/` 的执行和分析记录。

独立核验从原始 `metrics.jsonl` 重算第 2、3 步的 token、吞吐、reward、阶段耗时，核对最终 Hydra 配置、提案和裁决指纹、源码与启动脚本指纹、费用和传感器显存汇总。显存核验基于保存的采样汇总，没有逐采样 HBM trace，也不是多账号可信采集。

```bash
# 将本目录归档解压到 /tmp/physics-evidence，历史归档解压到 /tmp/random-evidence。
python -m scripts.compare_search_runs \
  --random /tmp/random-evidence \
  --physics /tmp/physics-evidence/physics \
  --startup-failure /tmp/physics-evidence/control/startup-failure.json \
  --output /tmp/physics-comparison

python -m unittest discover -s tests -p test_search_comparison.py
```

原始训练核验需在保留原训练源码、模型和 stage 的远端环境运行 `scripts/verify_physics_run.py`，不能用下载后的简化结果替代原始日志核验。历史随机证据见 [high-order-evidence](../high-order-evidence/README.md)。本轮未进行额外 seed、配对复测或长期收敛实验。
