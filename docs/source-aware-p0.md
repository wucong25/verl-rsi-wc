# 源码感知与 P0 寻优验证

## 当前调用链

```mermaid
flowchart LR
    Resolve[Hydra 配置解析] --> Audit[配置审计与源码指纹]
    Audit --> Physics[阶段物理模型]
    History[历史实验与留出预测] --> Physics
    Physics --> Feasible[阶段显存准入]
    Feasible --> Search[覆盖探索、局部搜索、TPE、模型排序]
    Trace[真实训练观测] --> Diagnosis[瓶颈诊断]
    Diagnosis --> Search
    Search --> Controller[封存提案、预算和运行意图]
    Controller --> Trace
    Trace --> Evaluate[吞吐、工作量、Reward、显存检查]
    Evaluate --> History
```

| 能力 | 已有源码与证据 | 当前限制 |
|---|---|---|
| 真实训练 | `cli/physics.py` → `controller/loop.py` → `plugins/targets/verl/physics.py` → `qwen35.py`。启动前比较实际 Hydra 配置，并封存训练源码树、启动脚本、候选分布与硬件画像 | 固定 Qwen3.5 Geo3K MindSpeed 入口。其他模型和后端需要自己的适配器及实测能力表 |
| 物理与反馈 | `analyze/physics.py` 计算计算量、通信、单卡阶段显存及阶段步时。`knowledge/evolution.py` 根据前缀残差选择预测器，并独立验证快候选排序 | 平均形状无法精确复现动态微批及长尾。阶段耗时和总步时各自校准，分项误差可能被总误差抵消 |
| 显存安全 | `knowledge/evolution.py` 的阶段上界、局部误差与阶段 OOM 证据。`knowledge/boundary.py` 的误拒和边界验证。`cli/recover.py` 保存独立预算 | 上界为启发式。只有被测的拒绝候选可评估误拒，无法从已通过候选推断全空间误拒率 |
| 瓶颈诊断 | `runtime/runtime_collector.py` 与 `analyze/bottleneck_analyzer.py` 保留观测来源和统计口径 | 实际通信暴露、异步关键路径及动态微批个数仍需对应的跟踪数据 |
| 策略与比较 | `search/physics.py` 负责候选过滤。`search/strategy_manager.py` 负责 TPE、局部策略和单位成本策略收益。`cli/benchmark.py` 比较同预算封存协议 | 单候选池无法区分策略。少量历史样本、离线回放与不同工作负载实验无法证明对新任务的收益 |
| 专项工作流 | `plugins/workflows/{perf,population,kernel,schedule,dgm}.py` 及 `search/pipeline.py` | 各自使用专项目标及验证。模型训练采纳仍需要完整训练证据 |
| 硬件与放置 | `plugins/hardware/{base,ascend,bandwidth,topology,placement}.py` 与 `runtime/affinity.py` | 执行能力受设备、版本和目标适配器约束。尚无覆盖 910B、910C、950 的同口径性能矩阵 |

## 真机基线证据

提交 `04e6340` 使用 Qwen3.5-35B-A3B、Geo3K、MindSpeed 和 vLLM。在同一冻结协议下，两个搜索种子、五组各跑一次，实际只有 **1 个**配置。首轮 47 个显式配置中有 33 个进入排序，其中仅 1 个通过显存准入。十次均完成，0 OOM，按协议全部合格。协议允许 Reward 较参考均值下降最多 0.03，且检查 token 总量在参考值的 ±5% 范围内。共享基线为 **132.30 tokens/s/NPU**。

| 对象 | 开跑前预测步时 | 实际步时 | 预测显存点值 / 上界 | 实际峰值显存 |
|---|---:|---:|---:|---:|
| 同配置 10 次 | 155.88 秒 | 154.82–160.97 秒 | 51.24 / 60.53 GiB | 57.18–57.34 GiB |
| 单参数留出，actor token 上限 8192 → 6144 | 152.35 秒 | 166.50 秒 | 51.24 / 60.53 GiB | 56.92 GiB |

同配置的步时 MAPE 为 **1.44%**，历史常数对照为 **1.99%**，显存平均低估 **6.01 GiB**。留出配置的实测吞吐为 **123.65 tokens/s/NPU**，低于同配置重复测量的 **127.52–132.74**。模型预测留出更快，实际更慢。两者计分步的 prompt 签名一致。Actor 更新平均从 **36.41** 秒增加到 **42.26** 秒，模型预测由 **41.99** 秒降至 **39.49** 秒。需要进一步记录实际微批数量、装箱填充率和调度等待才能归因。这条留出记录不用于拟合后再计算相同预测的误差。

新版在 veRL Actor 更新期间记录 `prepare_micro_batches` 的实际微批个数、序列数和准备耗时。观测按 worker 调用统计，包含可用的预热调用，保持与计分步耗时的口径区别。采集读取容器长度，无设备同步或张量复制。无此源码入口的后端会缺少对应观测。

## 使用方法

对训练 checkout 定位实际存在的源码符号。清单的 `relationship` 描述绑定类型。样例中的 `workload_entry` 指阶段入口，配置读取和运行时生效由目标的 Hydra 审计与运行遥测验证。为已核对的源码文件固定 `sha256` 后，偏离的版本会显式标为 `source_changed`。

```bash
python -m rsi source-audit --root "$VERL_CHECKOUT" --resolved resolved.yaml \
  --manifest examples/source-registrations-verl-v1.json --output source-audit.json

python -m rsi physics plan --context ctx.json --baseline reference.json \
  --history history.json --space space.json --minimum-admissible 2 --output plan.json
```

预检照常写出完整提案，再按最低候选数退出。离线 `benchmark` 支持重读原真机目录，报告每轮可行配置数、被过滤的阶段、每组实际搜索过的配置序列及与随机组序列不同的种子数。用新版回放上述原始目录，实际选中配置数为 1，Adaptive 与 Random 序列不同的种子数为 0。首轮有 31 个候选触发 aggregate 上界，9 个触发 transition，9 个触发 actor 更新上界。阶段过滤可以同时触发。策略排名还需要充足的独立配置与配对复测。

当既有前瞻排序门槛通过时，模型策略用每秒期望正收益排序。它以当前实测最佳吞吐为比较点，使用限制幅度的对数正态残差近似，并用已有失败风险估计折扣。显存准入仍按现有上界验证。

参考显存估计器的 `rl/estimator.py` 将角色驻留区间及阶段区间合并，`profiler/verl_trace.py` 将完整 trace 区间与 allocator 历史对齐，可输出每设备、阶段、步骤的 allocated 和 reserved 峰值。当前接入其已匹配的 JSON 行，保留原始时间窗口，保持每设备及两种 allocator 口径独立。设备 HBM 的现有安全门槛继续使用设备监控数据。 [参考实现 d5396d6](https://github.com/verl-project/verl-ascend-recipe/tree/d5396d65f81622270c08842913a48f01be0644fe)

```bash
python -m rsi diagnose --input trial-001/observation.json \
  --allocator-windows matched-allocator-windows.json --output diagnosis.json
```

## 后续验收

- P0 需要前瞻采集动态微批和阶段切换事件，校准同口径显存，在同预算、多种子且确认有多个安全有效配置的协议下检验排序和搜索效率。
- P1 的跨设备权重同步、异步关键路径和共卡异卡联合预测需要各执行后端的可验证事件与资源模型。
- P2 需要跨模型、硬件和任务的独立留出，验证知识适用性及模型采纳门槛。
- P3 需要对源码动作逐项验证数值语义、端到端收益及恢复路径。
