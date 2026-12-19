# veRL 运行数据驱动寻优

## 现状审计与优先级

上一轮 6 次真机实验全部通过质量与显存检查，最佳吞吐 136.12 tokens/s/NPU，基线 133.75。步时 MAPE 1.34%，常数控制 1.35%，15 对仅排对 2 对。预测显存上界平均留下 9.39 GiB 余量。优化目标是提高单位设备时间的可复现收益。

| 优先事项 | 既有代码与依赖 | 本次实现 |
|---|---|---|
| 真实运行证据 | runtime/stage_telemetry、analyze/stage_memory、analyze/event_graph、cli/diagnose | 真实 worker span 区间联合、明确来源绑定、对齐的 profiler DAG 与依赖校验 |
| 搜索决策 | knowledge/evolution、search/physics、search/iteration、search/strategy_manager | 保留阶段显存门槛，新增可选连续参数 GP、主动学习及按成本分配策略 |
| 实验验收 | evaluate/checks、cli/efficiency、cli/benchmark、adopt/performance | 实测多目标前沿、预测显存余量、配对 seed bootstrap 和同耗时收益 |

```mermaid
flowchart LR
  W[veRL / Megatron / vLLM worker span] --> A[analyze: stage memory and observed DAG]
  T[Aligned profiler export] --> A
  A --> K[knowledge: scoped feedback]
  K --> S[search: physics safety and adaptive acquisition]
  S --> C[controller: frozen trial]
  C --> W
  C --> E[evaluate: receipts and Pareto]
  E --> K
  E --> D[adopt: existing quality and gain checks]
```

## 运行时事件

事件仿真接口保留。新接口按实际 timestamp 计算事件区间并集和有证据支持的最长依赖链，跨 rank/stream 的因果边须显式提供。没有覆盖的时间不能解释为设备空闲，通信 active time 也不能直接解释为暴露通信耗时。历史 worker span 可以离线回放；新采集的 span 附加实际 hook 符号。现有 worker 采样窗口覆盖参数加载、actor update 和 rollout，不等于完整评分步。

```bash
python -m rsi diagnose --input "$RUN/trial-001/observation.json" \
  --event-trace aligned-events.json --output diagnosis.json
python -m rsi diagnose --input "$RUN/trial-001/observation.json" \
  --chrome-trace trace.json --trace-bindings bindings.json --output diagnosis.json
python -m rsi diagnose --input observation.json --cann-db ascend_pytorch_profiler.db \
  --cann-window-ns "$START_NS" "$END_NS" --output cann-diagnosis.json
```

归一化事件 JSON 使用 schema 1、clock_domain、window_ns 两个整数时间边界及 events 列表。每条事件声明 id、phase、kind、source、lane、start_ns、end_ns 与可选 after。只有明确独占的 lane 才能声明 exclusive_lanes。kind 包括 compute、communication、h2d、d2h、weight_sync、rollout、scheduler、worker_scope、other。Chrome trace 绑定文件使用 clock_domain、window_ns、bindings，其中每项包含 category、name、kind、phase、source。仅导入完整的 X 类事件及精确名称匹配。不同设备或主机的时钟对齐需要采集侧证据。

CANN SQLite 适配器使用只读连接，通过 TASK 与 COMPUTE_TASK_INFO、COMMUNICATION_TASK_INFO、MEMCPY_INFO 的实际任务 ID 关联分类。窗口内只统计完整任务，单次最多 50,000 条；没有明确归属的任务单列。跨流及 host/device 因果关系、RL 阶段归因需要独立的同步证据。

## 后验寻优与安全

```bash
python -m rsi physics campaign --benchmark-arm adaptive --bayesian-search \
  --context ctx.json --history history.json --space space.json --stage "$STAGE" \
  --output "$RUN" --seed "$SEED" --trials "$TRIALS" \
  --timeout "$TIMEOUT" --total-seconds "$BUDGET"
```

仅用签名匹配且质量合格的同任务实测配置拟合 log throughput。数值轴使用 log ratio Gaussian kernel，类别轴使用相等核，混合低阶与联合交互。以 5% log-rate prior scale、1.5% observation noise 为初始假设，至少 4 个不同合格配置才启用后验。使用相同签名的可行/不可行测量估计平滑的可行性权重。OOM 历史风险与阶段显存上界依然由现有规则约束。权重和后验方差是选点启发式，需要真机校准。

只有重建的时间前缀评分同时满足误差优于常数控制 10%、至少 3 个评分样本、至少 3 对且排序准确率至少 60% 时，GP 才按单位耗时的期望提升选点。否则使用单位耗时的后验不确定性主动选点。前缀诊断仅用于探索策略判断，不能替代独立前瞻对照。原有随机、局部、TPE、物理策略仍由单位实际耗时收益分配预算。

## 联合评估

```bash
python -m rsi efficiency "$RUN"
python -m rsi benchmark --paired --run "$RANDOM_1" --run "$RSI_1" \
  --run "$RANDOM_2" --run "$RSI_2" --output paired.json
python -m rsi paired-search --context ctx.json --history enriched-history.json \
  --space space.json --stage "$STAGE" --output "$SUITE" --bayesian-search \
  --seed "$SEED_1" --seed "$SEED_2" --trials "$TRIALS" \
  --timeout "$TIMEOUT" --total-seconds "$BUDGET_PER_ARM"
```

Pareto 前沿最大化有效吞吐和 Reward、最小化实际步时与峰值显存。只使用质量、工作量和显存合格的实测记录。重复配置以中位数表示吞吐及步时，峰值取最大实测值。固定历史目标缺少独立 KL 校验，前沿不授权自动采纳。

配对比较保持硬件、模型、数据、历史前缀、预算、候选空间和完整源码封存一致；启用后验时 random 和 adaptive 均传相同的开关。每个 seed 比较相同实际候选耗时，prompt 签名不匹配的候选计入耗时但不能成为赢家。bootstrap 按配对 seed 重采样，报告 95% 区间、单位设备小时收益区间及小样本提示。建议至少五个独立 seed，完整训练仍需复测。

paired-search 交替两组的实验先后顺序，每个 seed 首组实测一次基线，第二组复用同一封存测量。两组账本均计入相同基线成本。完整性检查或零候选停止会中止套件，已完成的 arm 在恢复时不会重复执行。

历史 6 轮实际原始记录回放包含 11,906 条已闭合 worker span，原始数据缺少显式跨流依赖边。实测 Pareto 前沿包含五个配置，覆盖吞吐、Reward 与 HBM 的不同权衡；其中最高吞吐为 136.12，最低 HBM 为 40.57 GiB。启用贝叶斯策略的固定历史前缀回放仍在第二轮提出已测最佳配置，第三轮起提出不同的候选。新候选未实际运行，不能用原实验的后续测量计算新策略收益。

历史 Ascend CANN Profiler 单 rank 的 0.5 秒窗口回放解析出 19,198 个任务。通信活动并集 186.56 ms、计算活动并集 44.87 ms、D2H 活动并集 0.18 ms。原始记录缺少跨流依赖，不能判断通信暴露占比。

## 恢复已测阶段与低保真代理验证

```bash
python -m rsi enrich-history --run "$RUN" --baseline-dir "$BASELINE_DIR" \
  --output enriched-history.json
```

veRL V1 同步 trainer 的 step 包含 on_step_end 权重同步，原始日志键为 timing_s/update_weights。采集器增加该实际阶段及 advantage、可选 critic/reward/checkpoint 标签，同时保存 actor/ppo_kl、actor/kl_loss 与 rollout_corr/kl 等可用质量指标。KL 是日志观测，尚无独立 KL 准入阈值及梯度一致性验收。

已恢复原基线和六个候选的标签，形成 48 条热启动历史。权重同步 18.18–19.18 秒/步，六个实测阶段加总与实际步时的差额约 0.12–0.15 秒。使用 examples/event-graph-verl-v1-sync.json 可回放该同步执行顺序。原始封存记录及其预测保持原样，恢复的阶段可用于下一轮模型重建。

短前缀代理使用第二步实测吞吐，目标仍是第二、三步合并的评分吞吐，二者共享部分观测。对 7 个实测配置按顺序学习校准比例，前缀留出 3 个样本的 MAPE 为 0.41%，常数控制 0.85%，3 对排序均命中。样本量未达到预设提升门槛，当前未开启提前停止或低保真晋级，也没有真实算力节省数据。

## 后续验收

真实 Torch/CANN/HCCL 全链路采集与 profiler 事件跨流关联、端到端权重同步/H2D/D2H 暴露时间、异步执行的完整因果边、真实多保真 pilot-to-full 校准尚待接入。当前后端冻结训练步数与评分步骤，直接缩短步骤会改变评价协议，因此保留已有边界测量和普通实验的分开预算。完整 KL 与数值一致性校验也仍需独立证据。只有完成配对真机实验才能判断是否超过随机搜索。

### Hardware capacity diagnosis

The campaign passes the hardware-specific memory safety limit into runtime diagnosis. A measured peak at or above 90% of this limit prioritizes capacity-related axes. When attributed stage samples also reach that threshold, the diagnosis identifies the highest observed stage; otherwise the stage is unknown. The diagnostic threshold is a heuristic and does not change the existing hard memory gate. `rsi diagnose --peak-limit-gib 62` enables the same offline rule. Stage wall fractions are recorded independently of exposed critical-path fractions, since overlapping stages can exceed the step duration in aggregate.

### Validation (2026-12-19)

The merged Ascend hardware abstraction and runtime-search implementation passed all 182 unit and integration tests in the Ascend container with CANN environment initialized. Python source and test files were checked against the local tree by SHA-256. A replay of six previously measured Qwen3.5 runs with a 62 GiB limit identified generation as the largest observed stage in all six; trial peak HBM was 40.57?49.76 GiB. None triggered the 90% capacity diagnostic. These are historical observations reused for diagnosis; no new training throughput improvement is established by this validation.
