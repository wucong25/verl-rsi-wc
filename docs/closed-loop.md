# 阶段显存约束与自适应复测

## 自动诊断与迭代

`physics campaign --auto-evolve` 在一次启动后反复执行选点、训练、评估和重新建模。指定一个目标，`--target-rate` 用 tokens/s/NPU 表达，`--target-gain .10` 表示比冻结基线至少快 10%。以下示例把 145 tokens/s/NPU 作为目标，单次超时 1800 秒，总预算 24 次候选和 12 小时。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

python -m rsi physics campaign --auto-evolve \
  --context ctx.json --history history.json --space space.json \
  --stage "$STAGE" --output "$STAGE/auto-145" \
  --target-rate 145 --confirmations 2 --plateau-rounds 3 \
  --memory-probes 1 --gain-audits 1 \
  --trials 24 --timeout 1800 --total-seconds 43200
```

没有同任务历史时可省略 `--history`。自动模式允许围绕实测锚点生成单参数邻域，并在当前模型约束下尝试缩小 KV 预算或动态微批。

| 触发条件 | 下一轮行动 |
|---|---|
| 有新观测 | 更新阶段显存、步时和排序证据。只有前瞻步时和快配置排序都通过，才使用物理模型排序。 |
| 连续停滞，默认 3 次普通观测未刷新 0.5% 以上吞吐 | 用近期实测各阶段的中位耗时定位瓶颈，优先围绕当前实测快配置测瓶颈相关、尝试较少的单参数轴。没有适用邻域时，在符合显存和收益要求的配置中继续覆盖。 |
| 停滞且有符合条件的边界候选 | 在显式授权的 `--memory-probes` 次数内采集显存。测量反馈只用于显存模型。 |
| 收益门槛下方有待核实候选 | 在显式授权的 `--gain-audits` 次数内抽查。若抽查结果达到目标，该点需通过全新的普通复测才算达标。 |
| 某配置首次达到吞吐目标 | 对仍满足显存上界的同一配置立即安排复测。默认两次新实测均达到目标，并通过任务、质量和显存检查，第 2、3 步的 prompt 签名也必须一致。历史命中只能提名。 |

失败、测量、抽查及复测都占本次总次数和时间。基线也计入时间。运行在目标确认、预算耗尽、用户暂停或适用候选耗尽时结束。代码和评估口径按运行封存。达到吞吐目标的重复结果用于确认该工作负载下的表现，独立留出质量和相对随机搜索的优势仍需各自的对照实验。

- `progress.json` 保存当前目标、待复测配置、最佳实测和已用预算。每次 `proposal-NNN.json` 保存诊断、模型版本及下一步行动。`ledger.json` 和 `complete.json` 保存停止原因。达标退出的原因是 `evolution_goal_confirmed`。
- 在运行目录创建 `stop.request.json`，当前尝试结束后会暂停。移走该文件并用同一命令、同一目录恢复，已封存的尝试会通过记录重放。若中断发生在尝试启动后、观测封存前，需先核对进程和耗时，以避免重复占用设备。
- 新预算使用新输出目录，以旧运行的 `history.json` 热启动。新运行只用本轮复测确认目标。

## 已有实验的自适应恢复

适用于已有完整停止记录的单机 16 卡 Qwen3.5 / Geo3K 实验。先按[独立测量协议](stage-memory-recovery.md)完成一轮已知配置的采集。`prepare` 只生成计划，`run` 才会使用设备。所有恢复分支共享父实验剩余的次数和时间。下例假设首次测量已经完成，仍有 3 次、4500 秒可用。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
stage=/path/to/stage
python -m rsi recover prepare --mode adaptive \
  --parent "$stage/stopped-run" --previous "$stage/memory-measurement-01" \
  --output "$stage/adaptive-01" --trials 3 --seconds 4500
python -m rsi recover run --stage "$stage" --output "$stage/adaptive-01"
python -m rsi.cli.efficiency "$stage/adaptive-01"
```

若现场测量显示原单次上限不足，可在准备新分支时显式传入 `--timeout 2100 --seconds 6300`。这会在新协议中同时记录父上限与分支上限，且只在共享账本仍有足够秒数时执行。不传 `--timeout` 时沿用父协议。已经启动的尝试不能延期。

## 每次反馈如何影响决策

1. v3 保留原聚合显存上界。对存在有效实测标签的每个阶段，计算校准估计值加上单侧误差余量。首次标签用于校准，后续前缀低估误差取最大值，至少保留配置的显存不确定量。同一并行与卸载组合有 3 个以上校准后误差时使用该组，否则使用跨组合误差。这个上界是经验估计，没有统计覆盖保证。
2. 取聚合与所有有效阶段上界中的最大值，要求不超过总容量减安全余量。缺少标签的阶段保持未激活，不能降低聚合约束。普通搜索和恢复分支都使用此判断。完整测量要求加载、生成和更新各自在每卡至少有两条有效样本。
3. 前几次从原候选空间和基线中选择与已测点差异大的安全配置，排除失败、超限和重复测量的配置。每次启动前写入 `decision-NNN.json`，保存候选上界、排除原因、选择路径和预测。结束后写入 `feedback-NNN.json`，更新模型版本和验证结果。新测量失败或阶段覆盖不完整时停止。
4. 最后一次关闭采集，从完整实测且当前仍安全的配置里复测。若没有新的安全测量点则提前执行复测，连复测点也没有则停止。步时排序要求至少 3 条匹配当前版本及前缀的真实前瞻样本，且非恒定模型的对数 MAE 比常数预测低超过 10%。未通过时优先复测历史合格吞吐最高的安全点，没有性能数据时用显存上界打破平局。历史数据不计作本轮新收益。

## 评估口径

常规实验目录和自适应分支都可以传给 `python -m rsi.cli.efficiency DIR`。自适应报告包含前置测量，普通报告从候选 1 开始。两者均不计基线耗时。对指定的历史热启动父实验可以追加以下选项。

```bash
python -m rsi.cli.efficiency "$stage/adaptive-01" \
  --historical-comparison reports/evolution-live/comparison.json \
  --reference-rate 142.3138453
```

| 输出 | 解释 |
|---|---|
| step / constant | 对同一批通过质量检查、可按运行前历史复算的未插桩样本，计算步时 MAPE 与对数 MAE |
| ordering | 仅在实际执行且预测可验证的点计算 Spearman、Top-3 召回。少于 3 条、常数排序或 Top-K 边界并列时相应指标为空。不同轮次的模型可能不同，不能解释为整个搜索空间的排名精度 |
| memory | 峰值与各阶段的平均和最大低估量、上界违反比例、最大超出量。OOM 只统计失败，不当作真实显存需求 |
| safety | 运行前预测可复核且上界符合门槛的次数、其中的设备 OOM 比例，以及 OOM 已采到的显存峰值超出预测上界的最大值 |
| curve / time_to_percent_s | 候选完成时更新相对基线的最好增益，以及首次达到 3%、5%、7% 的累计秒数 |
| gain_auc_seconds / time_weighted_gain | 最佳增益阶梯曲线的时间积分及时间均值。失败和测量都占用时间。最后一个点没有后续观测时间，单独看最终增益 |
| relative_regret | 1 减去本次最佳吞吐与指定参考吞吐的比值。参考值应来自可比的工作负载，不代表全局最优 |
| historical_candidate_cost | 拼接热启动父实验实际候选及恢复分支的耗时，与历史随机和冷启动组截到最短共同时间。历史数据获取成本和跨时段差异仍需单独考虑 |

所有比例使用小数。缺乏证据时输出 null。`--horizon` 可截取候选执行时间，跨越截止点的尝试只计截止前时间。测量吞吐、步时与启动时间不参与性能模型或收益统计。一次复测最多提供一个新性能样本，不能验证排序胜过随机搜索。

若自适应分支因测量失败停止且尚未执行任何性能复测，可用该分支作为 `--previous`，指定新的输出目录与 `--trials 1` 单独复测。控制器递归核验前序测量及共享账本，只有完整测过且重建后仍满足约束的配置才可选。参见[实测结果](../reports/closed-loop/README.md)。
