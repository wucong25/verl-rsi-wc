# v5 显存误拒、局部区间与独立边界探测

[后续真机验证与逐轮对照](validation.md)覆盖 1 次边界探测和 6 次普通搜索。以下回放保留训练前的预测。

## 24 条历史记录回放

使用上一轮 Qwen3.5-35B-A3B、Geo3K、16 个 Ascend 逻辑设备的封存基线和 24 条反馈。未新增训练。下面两种统计的分母和所用数据不同，详见[逐条记录及探测建议](replay.json)。

| 指标 | 结果 | 口径 |
|---|---:|---|
| 前缀回放误拒 | 1/16（6.25%） | 只用此前记录拟合，检查实测合格且峰值不超过 62 GiB 的样本 |
| v5 前瞻误拒 | 暂无 | 仅接受与当时前缀重算一致的同版预测 |
| 当前模型重检 | 6/13 | 用全部历史复核去重后所有记录均合格且未越限的配置 |

前缀误拒发生在关闭参数卸载、KV 0.40、rollout TP4、block12。实测 57.30 GiB，前缀上界 62.62 GiB。它与历史随机赢家的 TP8 配置不同。当前重检的 6 条拦截都来自聚合上界，包括上一轮 RSI 最佳配置。未运行的候选缺少真实标签，上述统计无法代表整个搜索空间。

## 决策规则

- 每次提案输出 false_rejections。observed_support 包含回放及可验证的记录，recorded_only 只统计当前版本可复现的预报，current_recheck 单列用全量样本重检的结果。误拒率按已知安全样本中被拦截的比例计算。局部探测评分用 Beta(1,1) 平滑后的 (误拒数+1)/(样本数+2)。
- 局部匹配要求训练和推理并行布局、卸载、重计算类型、有效微批 token 数、并发、预填充及梯度重叠等条件一致，KV 差不超过 0.075，重算层数差不超过 4。至少有 3 个不同匹配配置时，聚合与各阶段分别采用对应预测器在局部前缀上的最大单侧误差，否则退回分组或全局误差。peak_interval 为非对称经验预测区间，保留原始不确定度下限，不承诺固定统计覆盖率。最终上界仍取聚合、阶段、激活、切换和 OOM 约束的最大值。
- 普通搜索保持 62 GiB 门槛。独立探测优先选择有潜在收益、靠近门槛、区间宽且局部误拒风险高的候选。评分为乐观收益 × (1+局部误拒估计) × 区间宽度 / ((1+距门槛的绝对值) × 预计耗时)。乐观收益采用相对基线预测增益加步时对数误差尺度的非负部分，仅作启发式排序。
- 门槛内候选须距边界不超过原始不确定度且局部样本不足。门槛外只允许聚合上界单独越限，越限量不超过原始不确定度，点预测不越限，且完全相同的配置有合格实测，所有同配置峰值加原始不确定度仍不越限。阶段、切换、激活、OOM 和并发限制均不能豁免。探测有真实 OOM 风险。
- 探测有独立协议、次数、耗时和记录。失败、质量不合格或峰值超限立即停止。measurement_only 记录只参与显存学习，不参与步时拟合、收益、提前达标或采纳。下一轮通过 history.json 继续。v5 的步时门控需要重新积累同版前瞻证据。

## 使用示例

在仓库根目录执行。以下命令先生成候选并预览，不启动训练。CTX、BASELINE 和 HISTORY 分别指向同一冻结任务的上下文、reference.json 和 history.json。默认扩展基础配置，可用 --space 传入自选锚点列表。

~~~bash
python -m rsi physics expand --context "$CTX" --output expanded.json
python -m rsi physics plan --context "$CTX" --baseline "$BASELINE" --history "$HISTORY" \
  --space expanded.json --boundary --output probe-plan.json
~~~

本例默认生成 24 个组合，动态微批 token 上限取 6144、8192、12288，并发上限取 32、256，预填充 token 上限取 4096、8192，DDP 梯度归约重叠取开或关。保留动态分批和总训练批次。令牌上限跟随锚点及序列约束变化。梯度重叠只调整 DP 归约暴露时间，开启时使用运行时重叠先验，实际效率仍需测量。已用远程启动器的只解析模式核对 6144 / 32 / 4096 / 开启组合，同时检查由 Hydra 联动的 ref 和 rollout log-prob 上限，该组合只做配置检查，实际训练组合见真机验证表。

回放候选池合并原 23 个非基线组合与 24 个扩展组合。24 条历史反馈后，边界建议为参数卸载开启、KV 0.6、uniform1、rollout TP8、微批 6144、并发 256、预填充 8192、开启梯度归约重叠，预测上界 60.19 GiB。后续按该建议独立运行了 1 次探测。

下面的命令会启动真实训练，需要另行分配预算。STAGE 指向已冻结的训练目录。使用独立新目录，示例预算含基线和失败成本，实际执行次数可能不足。普通搜索使用另一目录及独立预算，去掉 --boundary 并传入探测产生的 history.json。

~~~bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
python -m rsi physics campaign --context "$CTX" --stage "$STAGE" --history "$HISTORY" \
  --space expanded.json --boundary --trials 2 --timeout 1800 --total-seconds 5400 \
  --output "$STAGE/probe-v5"
python -m rsi.cli.efficiency "$STAGE/probe-v5"
~~~
