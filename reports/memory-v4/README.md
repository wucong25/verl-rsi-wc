# 显存反馈与自进化搜索 v4

本轮沿用 Qwen3.5-35B-A3B、Geo3K、MindSpeed 和 16 个 Ascend 逻辑设备，训练 4 步，统计第 2、3 步。每次运行前保存预测，完成后重建模型。显存门槛保持为 64 − 2 = 62 GiB。阶段测量来自上一轮，新一轮关闭采集以评估吞吐。

## 搜索决策

- 逐个 PP 分区计算激活。按层估计序列分片、稠密投影、按 top-k 路由的专家投影和分发缓冲区。稠密与专家投影分别按 TP 和 ETP 分片。uniform 保存分组边界，按最大重算组估算临时空间。block 保存前 N 层边界，其余层保留激活。常驻部分乘流水线在途微批数，临时部分只计一份。按同布局实测 update_actor 加上分析模型的差值，构成额外约束。
- 有阶段观测后，切换预算取重载分块、重分片缓冲区、同布局全卡峰值与三个阶段最高值之差、原始不确定度四者的最大值。该预算加到已校准的阶段峰值上界计算中。TP4 历史样本的差值为 4.289 GiB，可能含未监控阶段或采样误差。分块大小采用已有 reshard_buffer_gib 代理，仍缺逐次分配跟踪。
- 设备 OOM 只提供约束。保持布局及其他控制项不变时，若候选在故障阶段每个 PP 分区的所有建模分量都不降低，则禁止运行。故障阶段未知时要求所有阶段都满足该条件。此规则允许跨 KV、微批与重计算参数传播。非设备异常不触发该规则。物理 HBM 和分配器可用量仍有差别。
- 取聚合、阶段、激活差值、切换和 OOM 约束的最大值。对历史 TP4、block1、KV 0.4 样本回放时，截断在该次 OOM 之前的前缀给出 75.07 GiB，旧版为 58.81 GiB，实测下限 63.98 GiB。该案例参与过设计，只能作为回归检查。

## 实验协议

原搜索空间无新增安全候选。两轮采用同一组 80 个组合，参数卸载开关 × KV {0.35, 0.375, 0.45, 0.50, 0.55} × {uniform1, block12, block14, block16} × rollout TP {4, 8}。首轮从历史 12 条记录开始，次轮继承首轮结果。每轮最多 6 次，单次超时 1800 秒，总预算 10800 秒。账本保守计入复用基线的 1179.43 秒，比较搜索成本时只累计新增候选，包括失败和质量不达标的运行。

通过条件为运行成功、正吞吐、有限指标、显存不超容量、token 数相对基线偏差不超过 5%、reward 至少 0.209062488。第二轮通过以下方式启用严格提前停止。运行目录复用基线时需使用相同冻结工作负载及已核对的 reference.json。预测复核使用对应封存版本。

~~~bash
python -m rsi physics campaign --context ctx.json --history "$FIRST/history.json" \
  --stage "$STAGE" --output "$SECOND" --space space.json --seed 20261214 \
  --trials 6 --total-seconds 10800 --timeout 1800 --stop-above-rate 142.31384528761234
python -m rsi.cli.efficiency "$SECOND" --reference-rate 142.31384528761234
~~~

[覆盖轮](coverage.json)和[排序轮](ranking.json)保存了脱敏结果、逐次预测、原始记录摘要和门槛。历史随机组来自[原始对照](../high-order-evidence/random)，按本轮质量门槛复核后赢家仍合格。两组运行时段、搜索空间和历史反馈不同，单种子结果无法分离各项改动的贡献。

## 结果

排序轮最佳为第 5 次，模型排序选择关闭参数卸载、KV 0.35、rollout TP8、block12。实测 139.85 tokens/s/NPU，147.44 秒/步，峰值 53.47 GiB，reward 0.21375。相对复用基线 133.58 提升 4.70%，低于随机最佳 142.31 约 1.73%。无独立复测或发布。两轮共消耗 14428.37 秒新增候选时间。

| 组别 | 合格 | OOM | 6 次候选分钟 | 含基线最佳吞吐 | 各自基线增益 | 共同 98.71 分钟增益 | 窗口内时间加权增益 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 覆盖轮 | 3 | 0 | 121.63 | 133.58 | 0% | 0% | 0% |
| 排序轮 | 6 | 0 | 118.84 | 139.85 | 4.70% | 2.32% | 1.86% |
| 历史随机 | 4 | 2 | 98.71 | 142.31 | 7.03% | 7.03% | 2.05% |

[共同窗口](comparison.json)截止于 5922.90 秒，排序轮第 5 次在 5928.25 秒才完成。统一按 133.58 基线重新计算，随机组增益 6.54%，时间加权增益 1.91%。排序轮还使用了覆盖轮的历史反馈，表格将两轮成本分列。

覆盖轮 3 条合格样本触发分组预测器切换。排序轮 4 次模型排序、2 次覆盖探索。在该轮 6 条前瞻样本上，步时 MAPE 为 0.68%，常数对照为 2.35%，Spearman 为 0.943，Top-3 召回为 2/3。显存点预测最大低估 5.26 GiB，6 次均未越过预测上界。这个小样本只检验了已选中的配置，无法估计被过滤候选中有多少实际可行。下一轮应优先对比同一空间、相同反馈和预算下的搜索策略，并重复测试赢家。

| round | selection | offload | KV | TP | recompute | tokens/s/NPU | reward | peak / upper GiB | qualified |
|---|---|---|---|---|---|---|---|---|---|
| coverage 1 | prediction_failed_coverage | False | 0.35 | 4 | uniform1 | 129.49 | 0.22500 | 57.21 / 59.43 | True |
| coverage 2 | prediction_failed_coverage | False | 0.35 | 8 | block16 | 136.99 | 0.20531 | 54.13 / 59.44 | False |
| coverage 3 | prediction_failed_coverage | True | 0.55 | 4 | uniform1 | 125.22 | 0.21656 | 50.18 / 59.22 | True |
| coverage 4 | prediction_failed_coverage | True | 0.35 | 8 | block16 | 135.02 | 0.19688 | 44.93 / 50.73 | False |
| coverage 5 | prediction_failed_coverage | True | 0.35 | 4 | block16 | 127.79 | 0.18563 | 46.74 / 52.64 | False |
| coverage 6 | prediction_failed_coverage | True | 0.5 | 8 | uniform1 | 132.29 | 0.22219 | 47.02 / 56.00 | True |
| ranking 1 | physics_cost_rank | False | 0.35 | 8 | uniform1 | 136.67 | 0.22219 | 54.14 / 59.42 | True |
| ranking 2 | physical_coverage_exploration | True | 0.55 | 8 | block16 | 134.01 | 0.23062 | 50.04 / 56.99 | True |
| ranking 3 | physics_cost_rank | True | 0.35 | 8 | block12 | 135.73 | 0.21375 | 50.41 / 56.72 | True |
| ranking 4 | physical_coverage_exploration | True | 0.55 | 4 | block16 | 128.82 | 0.21375 | 49.90 / 58.55 | True |
| ranking 5 | physics_cost_rank | False | 0.35 | 8 | block12 | 139.85 | 0.21375 | 53.47 / 60.95 | True |
| ranking 6 | physics_cost_rank | False | 0.35 | 4 | block14 | 131.57 | 0.24187 | 57.40 / 60.87 | True |

### 搜索空间的限制

[随机组第 4 次](../high-order-evidence/random/trial-004/observation.json)与排序轮最佳在五个搜索字段中仅 KV 预算不同，分别为 0.40 和 0.35。随机赢家实测峰值 56.76 GiB。新空间没有 0.40，即使单独代入该配置，覆盖轮前、排序轮前、排序轮后的聚合上界仍分别为 62.63、62.62、66.90 GiB，均超过 62 GiB。这提示聚合余量可能误拒可行配置，跨时段数据无法将吞吐差异归因于 KV。建议单独统计历史成功点的误拒率，以独立探测预算复核边界。
