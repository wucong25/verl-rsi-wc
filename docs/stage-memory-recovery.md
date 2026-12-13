# 阶段显存反馈与独立恢复分支

本功能针对热启动实验中“显存预测器切换后没有可选候选”的问题。原实验记录和安全余量不变；新增 worker 阶段采集、单侧低估验证、候选集合变化审计，以及独立预算的测量入口。

## 阶段采集与异常归因

`recover run` 显式开启采集；普通优化运行不自动插入测量钩子。通过封存源码的 `compat/sitecustomize.py` 安装延迟导入钩子，覆盖已适配的 verl `ActorRolloutRefWorker.init_model/update_actor` 和 vLLM/vLLM-Ascend worker `load_model/execute_model`。不同版本的方法不存在时不会伪造采样结果，最终报告会列出缺失阶段。

| 阶段 | 标识 | 采集内容 |
|---|---|---|
| 参数加载 | `parameter_load` | worker 初始化或加载方法的进入、完成和异常 |
| rollout | `gen` | 执行模型/生成方法的进入、完成和异常 |
| actor update | `update_actor` | 更新方法的进入、完成和异常 |

每个进程写独立的 `stage-events/<pid>.jsonl`，保留 span、时间、PID、可见物理设备映射、allocated/reserved 边界值和驱动 free/total 显存。已有 HBM 采样器另外写 `hbm-trace.jsonl`，记录读取起止时间和分卡物理显存。

测量钩子在已经初始化的设备上同步，不重置 allocator 峰值计数器。同步及采样会改变时序，因此分支结果标记 `measurement_only=true`：反馈模型只学习峰值和有效阶段显存，**不学习步时、阶段耗时或吞吐，不临时采纳或发布配置**。

`stage-memory.json` 合并物理采样和已同步的驱动边界采样。只有每张预期设备至少有 2 个可归属样本、阶段无异常或未闭合 span，才输出 `stage_hbm_gib`。不同阶段重叠、覆盖缺失、读取异常、损坏事件不生成阶段回归标签；allocator allocated/reserved 仅作诊断，不替代物理 HBM。短 decode 调用可以使用驱动边界样本，不依赖外部采样恰好命中。

异常与具体 PID、span、阶段绑定：明确的设备分配失败标为 `device_oom`，Python `MemoryError` 标为 host allocation failure，其他异常保留 worker exception；进程突然消失只能报告 incomplete span。Ray 提示文字中列出的“可能因 OOM killer”不是设备 OOM 证据。结构化设备 OOM 证据优先于文本 traceback 猜测。

边界：这些是采样峰值，不是连续硬件追踪；同设备其他进程仍可能污染读数。当前冻结 Qwen 目标是单机 16 张 Ascend 卡，依赖同机时钟与正确的可见设备映射。新增硬件/worker 实现需要适配采样后端与方法钩子，缺失覆盖会显式显示。

## 显存模型切换验证

`feedback-evolution-v2` 保留 global/local/regime/constant 四个预测器。对峰值或阶段显存切换，除原来的至少 3 个前缀样本、MAE 至少降低 10% 外，还要求新预测器的**平均和最大单侧低估误差均不高于 global**。

单侧低估定义为 `max(0, actual − predicted)`。`memory_validation` 分别输出全前缀回放与真正前瞻样本的均值、最大值和低估频率，并另外统计运行前保存的显存上界在前瞻样本上的越界比例、平均越界量和最大越界量。没有前瞻样本时输出空指标，不以回放替代。

每份 proposal 的 `memory_transition` 在**相同剩余候选集合**上比较新增反馈前后的预测器、可选数量、被移除/新增的配置和固定安全阈值。这是审计，不会回退到较宽松模型以恢复候选，也不会降低安全余量。

这些约束不保证显存预测准确，也不保证永远存在安全候选。真实值超过预测上界仍是必须保留的失败证据。

## 性能排序门槛

冷启动或只有历史回放时，默认保留覆盖探索。只有同时满足以下条件才开放模型排序：

- 至少 3 条当前模型版本保存的前瞻步时预测；版本、前缀 revision 和各预测器预测值均匹配。
- 所选预测器不是 constant。
- 在这些新前瞻样本上，所选预测器的平均绝对 log 误差比 constant 低至少 10%。

达到样本门槛后，步时预测器选择也使用这组前瞻误差。后续失效会重新关闭排序；预测器通过门槛后仍保留原来的覆盖探索比例。历史回放用于校准，但不能开启此门槛。版本升级后的旧 forecast 不会被冒充为新版前瞻证据。

## 无安全候选时怎样恢复

原控制器仍记录 `needs_memory_measurement_or_smaller_candidates` 并结束，proposal 提供显式恢复入口。恢复分为两个命令：`prepare` 只生成独立协议，`run` 才执行。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# parent 必须是完整留证、无未对账执行的策略停止实验。
# output 是同一 stage 下的新目录，不能位于原 parent 内。
python -m rsi recover prepare \
  --parent /path/to/stage/stopped-run \
  --output /path/to/stage/memory-measurement-01 \
  --mode measure_known_safe --trials 1 --seconds 1500

# 显式执行新的测量协议；不是恢复旧控制器。
python -m rsi recover run \
  --stage /path/to/stage \
  --output /path/to/stage/memory-measurement-01
```

`measure_known_safe` 选择已有合格实测、且峰值低于原安全阈值的最低显存配置，进行一次阶段测量。已测安全不是未来一定安全的保证，失败仍计入预算。

`smaller_space` 则从原基线构造 actor 参数卸载开启、KV 比例 0.3/0.2 的配置；要求未尝试、解析显存更小、至少容纳一条 rollout 序列，并继续通过**原安全余量**的校准上界检查。若仍没有候选，拒绝生成执行计划，提示先做已知配置的测量，不强行运行。

```bash
python -m rsi recover prepare \
  --parent /path/to/stage/stopped-run \
  --output /path/to/stage/smaller-measurement-01 \
  --mode smaller_space --trials 2 --seconds 3000
```

两个分支都属于带采集的测量，不能直接比较其吞吐与原实验。更小空间是显式新协议，不是原 23 候选空间的续跑。最终选出的配置若需性能结论，应另行进行不带采集的预算化复测。

## 协议、预算与反馈文件

准备阶段固定 `branch-protocol.json` 和摘要，记录父实验指纹、模式、配置、上下文、源码、独立次数与时间预算。执行前复核父记录、模型结构、训练源码和 launcher。所有同一父实验的分支共用 stage 下 `.recovery-budgets/` 的锁与预算账本；次数和耗时不超过父实验尚未使用的授权上限。

每次启动前先预留一次尝试和完整 timeout；结束后以实际执行耗时对账。崩溃留下的预留不会自动退还或重跑，需先核实进程与成本。不同分支不能重复花同一份剩余预算。准备多个协议不会启动训练，也不会授予额外预算。

输出 `measurement-*/observation.json`、阶段事件、HBM trace、`stage-memory.json`、`measurement-history.json` 和 `branch-complete.json`。另外生成 `recovery-history.json`，合并父实验已有反馈和本次测量，供后续**新 campaign** 显式用 `--history` 导入，不必丢弃此前学习结果。测量历史保留相同模型/工作负载 task identity；`measurement_only` 保证其耗时不训练步时预测器，也不会作为历史吞吐赢家。阶段覆盖是否完整单独记录，不把“命令退出成功”当成三阶段测量完成。

初版仅通过 CPU 合成采样、异常、预算、预测门槛和回归测试。后续已完成[16 卡真机闭环验证](../reports/closed-loop/README.md)，其中两次测量覆盖三个阶段，仍出现一次设备 OOM，复测没有新增合格收益。新版协议见[自适应复测](closed-loop.md)。

本次验证：远程隔离环境执行 `python -m unittest discover -s tests -q`，**121 项通过**；本地与远程 129 个运行源码文件的换行归一化摘要一致。真实 launcher 的 Hydra compose、采集环境传递和配置审计通过，训练进程入口被测试拦截，未启动训练。使用真实停止记录生成了 1 次、1500 秒的测量协议，仅准备未执行。首次 compose 暴露 CANN 重排路径问题，修复后复核通过，审计仍拒绝未声明路径变更。
