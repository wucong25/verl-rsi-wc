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

## 收益筛选与历史配置邻域

新版普通搜索先检查显存上界，再按预计吞吐筛选。乐观吞吐为预计吞吐乘以最多 1.10 的不确定度补偿。低于实测基线 90% 的候选被排除。覆盖探索优先选择乐观吞吐达到基线的候选，否则仅在剩余候选中距最高乐观吞吐 1% 以内的范围探索。全部低于收益门槛时以 `no_viable_gain` 停止。

默认空间围绕最多三个达到基线的历史配置做单项变更，重计算方法和层数作为一项。历史峰值有余量时，还尝试单独增加 0.05 的 KV 比例或 25% 的动态微批 token 上限。邻域预计吞吐为锚点实测吞吐乘以锚点和候选的预测步时之比。候选仍需通过原有阶段、切换和 OOM 约束，普通搜索的采纳也检查实测峰值是否超过安全门槛。传入固定候选文件时，可加 `--evolve-neighbors` 启用扩展。

执行成功、工作量相近的 Reward 不合格样本可校准步时和显存。默认保留 Reward 门槛。使用 `--ignore-reward` 时，整个实验按吞吐评估，仍检查工作量和显存。该模式与有 Reward 门槛的历史随机实验口径不同。

以下命令使用历史反馈生成只读计划。

~~~bash
python -m rsi physics plan --context "$CTX" --baseline "$BASELINE" \
  --history "$HISTORY" --space expanded.json --evolve-neighbors \
  --ignore-reward --output throughput-plan.json
~~~

含同样参数的 physics campaign 会启动有预算上限的实验。Reward 设置和邻域扩展开关均随实验协议保存。

在 Ascend 环境重跑 135 项测试全部通过。使用 v5 的 31 条反馈和原候选池做离线规划，关闭 Reward 门槛时，29 个通过显存检查的候选中有 10 个未通过收益筛选。首选预计吞吐为 143.17 tokens/s/NPU，显存上界为 59.58 GiB。保留 Reward 门槛时首选预计为 143.68 tokens/s/NPU，显存上界为 61.48 GiB。两组首选均通过 Hydra 配置审计，性能和峰值预测还需新增训练实测。

## 配对排序验证与收益误筛抽查

普通 `physics campaign` 默认打开轻量遥测。训练阶段复用已有 HBM 采样和 worker 时间窗，边界采样不做设备同步，生成阶段的 worker 边界最多每两秒采一次。归因证据不足的阶段在 `missing_stages` 中标记。支持的 vLLM v1 调度器额外记录每次有调度的批次中的序列数量、运行中的请求数量和序列槽位占用率。解码耗时从请求首次带已生成 token 进入调度起，累计到正常完成。P50、P95、P99 是直方图区间上界。调用方可用 `scheduler_ticks` 和 `completed_decode_requests` 检查覆盖量。阶段与调度产物位于 `stage-memory.json`，有效阶段 HBM 会自动进入显存反馈。

`physics paired` 用同一参考配置与至少两个候选交替测量。候选 JSON 是配置列表，每个候选相对 reference 只改变一个设置，重计算方法和层数视为一个设置。至少重复两轮，轮间反转参考与候选的执行次序。第 2、3 步的输入批次指纹必须一致。正常完成的两侧如果缺少指纹或指纹不一致，验证停止并保留已经消耗的预算。报告包含配对增益中位数、方向命中率、排序正确率，以及参与统计的数量。默认把 0.5 个百分点以内的差异视为平局，方向和排序都要求至少两对有效实测。

~~~bash
python -m rsi physics paired --context "$CTX" --baseline "$BASELINE" --history "$HISTORY" \
  --stage "$STAGE" --reference-config reference-config.json --space fast-configs.json \
  --order predicted --repeats 2 --timeout 1800 --total-seconds 14400 \
  --output "$STAGE/paired-predicted"
~~~

另一个独立预算使用相同参数、`--order random` 和新的输出目录，并加 `--compare "$STAGE/paired-predicted/paired-report.json"`。两组按实际消耗的共同时间窗口报告单次最佳吞吐和至少两次实测的最佳吞吐中位数。基线、失败和不完整配对均消耗时间。按吞吐单独验证时，两组可统一加 `--ignore-reward`。输出中的 `paired-history.json` 保存同任务的可用测量，供后续邻域搜索按配置聚合重复样本。

日常覆盖探索会对同一 rollout TP、PP、EP 与并发上限的低收益配置共享试验机会。一旦该组已有显著慢的实测，或一次低收益覆盖的结果低于基线，组内预计仍低于基线的近似配置会被抑制。历史锚点优先使用重复测量，按配置取吞吐中位数和已测峰值的最大值。

`physics plan --gain-audit` 可以预览抽查候选。使用新的目录执行 `physics campaign --gain-audit` 并显式指定小预算，会在显存安全且乐观吞吐位于收益门槛下方 5% 以内的候选中抽样。使用 `python -m rsi.cli.efficiency RUN_DIR` 查看每次尝试和可比较测量口径下的误筛率。实测达到基线并通过当轮检查时记一次误筛，结果仍只参与反馈。样本来自门槛附近，估计只适用于这一范围。
