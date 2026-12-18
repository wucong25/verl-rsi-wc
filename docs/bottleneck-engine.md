# 瓶颈驱动训练寻优

## Phase 0 源码审计

| 已有源码 | 复用与扩展 |
|---|---|
| `cli/physics.py`、`controller/loop.py`、`record/store.py` | 复用冻结协议、启动凭证、预算扣账、暂停与重放。新策略以显式开关接入。 |
| `analyze/inputs.py`、`analyze/physics.py` | 从 tensor header 与 Hydra resolved 配置建模，已有 Roofline、并行通信、HBM、重计算及流水线代理。当前关键阶段按同步顺序计时，异步资源竞争需要独立模型。 |
| `stage_telemetry.py`、`rollout_telemetry.py`、`analyze/stage_memory.py` | 已采集阶段 HBM、vLLM 调度统计、解码直方图与 prompt 签名。归一化观测接口需保留来源、时窗及缺测信息。 |
| `plugins/hardware` | 已有 Ascend HBM、拓扑、放置和 MindStudio 通信数据解析。通信参考带宽要求同一测量口径。 |
| `search/physics.py`、`search/iteration.py`、`knowledge` | 已有局部变更、实测 rollout 增量、显存上界与边界探测、前缀残差和排序门槛、目标复测。接入瓶颈诊断与按历史单位耗时选择策略。 |
| `evaluate/checks.py`、`adopt/performance.py` | 现有冻结任务检查 token 工作量、Reward、设备显存、吞吐。完整 KL 与数值校验尚未接入该任务。 |
| `plugins/targets/verl/physics.py`、`qwen35.py` | 冻结适配器使用 16 个逻辑设备、实际配置审计、设备锁及轻量遥测。当前模型与任务身份禁止跨任务直接重用残差。 |
| `plugins/workflows/{population,kernel,schedule,perf}.py` | PBT 有代际和 checkpoint 继承，kernel 有数值/梯度检查及微基准，schedule 有突变与实测 fitness，perf 有训练配对及推理搜索。专项工作流已有独立约束，统一全局资源时再复用。 |

v7 在快配置对上命中 1/3，实际步时预测 MAPE 为 9.62%，同期常数为 7.02%。低并发首次误判实测 100.64 tokens/s/NPU，历史随机 142.31 与 v7 的 139.84 来自跨时段试验。后续前缀回放复现了低并发决策错误，尚不能推断新版搜索优于随机。见[真机归档](../reports/memory-v7/README.md)和[搜索诊断](../reports/rsi-search-diagnosis.md)。

```mermaid
flowchart LR
  I[模型与配置] --> P[物理模型]
  T[训练遥测与 profiler 导出] --> O[统一运行观测]
  P --> D[瓶颈诊断]
  O --> D
  D --> S[候选与策略选择]
  S --> C[冻结控制器与目标执行]
  C --> E[评估与实验归档]
  E --> O
  E --> K[同任务反馈与策略收益]
  K --> S
```

顺序为源码审计、采集及瓶颈诊断、适应性搜索及离线回放、同协议真机对照。跨任务知识迁移、异步资源全局编排、精度与 kernel 联合采纳在真机对照之后推进。

## Phase 1 运行证据与诊断

`core/runtime_observation.py` 定义观测、指标值、来源、统计范围和实测/估算类型。`runtime/runtime_collector.py` 读取训练日志结果、物理显存采样和 vLLM 统计。`analyze/bottleneck_analyzer.py` 输出主瓶颈、次瓶颈、证据与允许执行的 Hydra 字段。没有可核验的收益估计时，`expected_gain` 为空。主导阶段是时间分布结论，其算子或资源根因需要进一步证据。

```bash
python -m rsi diagnose --input "$RUN/trial-001/observation.json" --output diagnosis.json
python -m rsi diagnose --input "$RUN/trial-001/observation.json" \
  --cann-directory "$PROFILER_EXPORT" --output diagnosis-with-cann.json
python -m rsi diagnose --v7-replay --input reports/memory-v7/validation.json --output replay.json
```

`--profiler` 也可接收归一化的单试验 JSON。示例字段为
`{"communication_exposed_ratio":{"value":0.25,"source":"scoped_profiler","basis":"step_wall_window","kind":"measured"}}`。
需要与评分步骤一致的暴露 wall-time 口径。CANN 原生导出使用已有 MindStudio 解析器，rank 内事件时间与 H2D 活跃带宽保留原口径。它们不能直接替代跨流、跨 rank 去重后的暴露时间。设备活跃率、算子耗时、CPU、带宽、空泡与竞争等缺失采样按缺测项输出；硬件和 torch 导出的自动归一化仍需在代表性 trace 上校验。

本次按原始 v7 归档回放六次实际候选。六次均识别 rollout 为主导阶段；第 4 次记录 rollout **122.00 秒**、**46,592** 次调度、每次平均 **25.26** 个序列。通信暴露占比保持缺测。这里复用的是已测数据，未运行新候选。

## Phase 2 适应性搜索

在原有 `physics campaign --auto-evolve` 命令追加 `--bottleneck-search`。边界测量、兑现目标所需的重复确认、显存和收益准入由既有策略与控制器执行。实验提案会记录 `runtime_diagnosis`、策略备选及实际单位预算收益。

- 随机策略从通过准入的候选取样。
- 局部策略按瓶颈相关的参数轴筛选单参数候选，优先保守实测收益。
- 离散 TPE 至少使用八个不同的合格已测配置，同配置重复用中位数聚合。对瓶颈相关列估计优劣组的平滑类别密度比。
- 自适应组的步时排序未通过验证且基线有 prompt 签名时，用签名匹配、质量合格的测量更新策略收益和 TPE。局部策略比较其余配置相同的单参数近邻。有双侧测量时用线性插值得到选点参考值。若区间两端都比已测最佳慢超过约 0.5%，降低该区间优先级。KV 预算只有单侧测量时，同等吞吐依据下优先探测显存上界更低的配置。每轮提案保存支撑测量和显存上界，并保留安全探索。
- 物理排序策略只有在既有前瞻验证门槛通过后才启用。各策略都有首次试验，随后按累计最优增益、实耗时间和探索奖励分配预算。失败计费，显存测量和确认不计为策略收益。

## 验证边界

本轮包含基于实际归档的诊断回放和 Mock Target 的策略、确认与重放测试。没有新增多 seed 真机数据，不能证明寻优效率优于随机。

### 五组对照命令

为同一 seed 的每组复用同一测量 `reference.json`，启用相同的阶段遥测、质量检查、候选网格与显存准入。候选运行失败计入各自预算。下面是运行模板，预算值需要按真机实验授权设置。

```bash
python -m rsi physics campaign --benchmark-arm "$ARM" \
  --context ctx.json --history history.json --space space.json \
  --stage "$STAGE" --output "$RUN" --seed "$SEARCH_SEED" \
  --trials "$TRIALS" --timeout "$TIMEOUT" --total-seconds "$SECONDS_BUDGET"
python -m rsi benchmark --run "$RUN_A_1" --run "$RUN_B_1" ... --output benchmark.json
```

`ARM` 取 `random`、`physics`、`feedback`、`tpe`、`adaptive`。物理组按原始物理模型预测步时选点，各组共享反馈校准的显存约束。TPE 训练数据不足时用安全随机取样，适应组根据瓶颈决定参数轴及策略。比较器要求每个 seed 五组齐全，至少两个独立搜索 seed，验证公共封存协议和每组可比的冻结基线，并输出同候选耗时最优、单位设备小时收益与各 seed 差值。

KL 与数值门槛、异步关键路径、可迁移知识和联合精度验证仍有独立验收项。当前阶段优先做真机采集核验及同预算搜索对照，再扩展联合配置空间。
