# verl-rsi

在 Ascend 上运行 Qwen3-30B-A3B 强化学习和性能进化。verl 负责 RL，`model_engine=megatron` 使用 MindSpeed 训练，vLLM 负责 rollout 和独立推理。实验结构参考 OpenRSI，保留候选、实测数据、裁决和入选配置。

## 当前支持的功能

架构按分析、搜索、评估与采纳的职责划分，详见 **[架构图、模块分工与迁移说明](docs/architecture.md)**。物理建模 RSI 使用 `analyze → search → evaluate → adopt` 统一控制循环，区分预测、实测和临时采纳；新增 `python -m rsi` 入口、逐轮记录、预算与恢复校验。PBT、kernel、schedule、推理等保留专用 workflow；旧 `python -m rsi.<模块>` 命令继续可用。新版源码不能直接续跑使用旧源码指纹的 campaign。

```bash
python -m rsi --help
python -m rsi toy --output /tmp/rsi-architecture-demo  # CPU 合成流程验证，不是性能实验
python -m rsi report --run /tmp/rsi-architecture-demo
```

新增 **[物理模型驱动 RSI](reports/physics-model.md)**：从真实模型 tensor header 与最终脚本配置建模各阶段计算、通信、传输和显存，用历史反馈校正残差、评估 OOM 风险并选择下一候选。支持预测失效回退、运行前封存预测、配置审计和预算内闭环。[6 轮真机验证](reports/physics-live/README.md)最佳提升 **1.82%**，低于历史随机搜索的 **7.03%**，尚未证明更高的搜索效率。

[反馈自进化模型热启动实验](reports/evolution-live/README.md)预算 6 次，实际执行 2 次后因无满足显存安全余量的剩余候选而停止：1 次成功、1 次 worker 异常，最佳提升 **0.36%**，含基线耗时 **43.94 分钟**。反馈触发了显存预测模型切换，但尚未证明搜索收益改善；详见[停止原因与模型反馈分析](reports/evolution-live/analysis.md)。

新增[阶段显存约束、自适应测量和搜索效率评估](docs/closed-loop.md)。`python -m rsi recover prepare --mode adaptive` 从已完成的[阶段测量](docs/stage-memory-recovery.md)开始，每轮更新模型，按聚合及分阶段显存上界筛选候选，最后关闭采集复测。测量耗时计入预算，测量吞吐不计入收益。`python -m rsi.cli.efficiency` 可复核预测、单侧低估、排序和等时长收益。

[v5 显存误拒与边界探测](reports/memory-v5/README.md)提供局部误差区间、独立探测预算和动态微批、推理并发、DDP 梯度重叠搜索示例。[真机验证](reports/memory-v5/validation.md)完成 1 次探测和 6 次普通搜索，0 OOM，2 次普通搜索合格。最佳合格候选 97.56，保留基线 133.58，未超过历史随机 142.31。 新版提供配对排序验证、普通训练遥测和收益误筛抽查。参见[执行示例](reports/memory-v5/README.md#配对排序验证与收益误筛抽查)。 [v7 真机验证](reports/memory-v7/README.md)中最佳合格候选为 139.84 tokens/s/NPU，排序门槛在 1/3 快配置对命中时保持关闭。

[显存模型 v4 与两轮真机对照](reports/memory-v4/README.md)记录了重计算、阶段切换及 OOM 约束。12 次无 OOM，模型排序选出的合格最佳吞吐为 139.85 tokens/s/NPU，较基线提升 4.70%，仍低于历史随机最佳 142.31。

[16 卡闭环实测与四次尝试明细](reports/closed-loop/README.md)记录了两次完整采集、一次更新阶段 OOM 和一次无采集复测。复测吞吐比基线低 0.19%，奖励未达标，没有新增合格收益。

| 功能 | 入口 | 当前范围 |
|---|---|---|
| 单次 RL 训练和评估 | `rsi.data`、`rsi.launch` | GSM8K 数据准备、训练、checkpoint 恢复、独立留出评估。可选 CPU Adam、NPU BF16 Adam 和 NPU FP32 Adam，显存需求由拓扑和工作负载决定。 |
| PBT 超参进化 | `rsi.population` | 多设备组并行训练，按验证分数和吞吐选择供体，继承模型与数据游标，扰动 LR、KL、clip、GRPO 方差归一化和 advantage estimator。支持复用首代、断点续跑、失败成员串行重试。完整优化器状态续跑适用于超参未变的幸存成员，已有单测覆盖。 |
| 训练性能寻优 | `rsi.perf train` | 搜索 TP、PP、EP、VPP、P2P 重叠、micro-batch、rollout TP、重计算、参数卸载及 CPU Adam 的 25%／50%／75%／100% 卸载比例。以吞吐和显存构建 Pareto 前沿，按有效 token 与验证分数裁决。 |
| 编排进化 | `rsi.schedule` | 比较共置、异步共置和独立 rollout 资源池。支持原生 Megatron VPP 的 microbatch 分组及 P2P 重叠，记录生成、更新和权重同步等阶段耗时。 |
| 通信和 H2D 画像 | `rsi.bandwidth`、`rsi.perf train` | HCCL all-reduce、pinned H2D 探针和 CANN Level2 SQLite/JSON 解析。候选自己的画像可指导后代，吞吐裁决使用独立的无 profiler 运行。 |
| 硬件感知放置 | `rsi.topology`、`rsi.perf train --placement-search`、`rsi.placement` | 自动采集卡间链路、PCI 和 CPU NUMA，实测不同 NUMA 的 pinned H2D。单机配对实测 rank、绑核与内存策略。多机可生成候选并交由既有 Ray 集群启动。 |
| PPO 内核进化 | `rsi.kernel`、`rsi.launch --policy-kernel` | 搜索等价裁剪表达式，用独立公式校验 loss 和反向梯度，并做多形状和留出复测。训练路径上 FP32 输入可执行候选，低精度走 verl 原实现。训练端到端收益仍待确认。 |
| 推理与多步 agent 调度 | `rsi.perf infer` | 搜索 TP/DP、MoE EP、并发上限、chunked prefill token 预算和可选 n-gram 投机解码。支持 FIFO、带老化的短请求优先、扫描/堆队列、轮询/事件派发及多步依赖回放。按贪心输出哈希、token 工作量、吞吐、goodput 和长尾裁决。 |
| 流水线发现模拟 | `rsi.pipeline_search --discover` | 搜索阶段放置、F/I 重叠及 W 拆分，考虑依赖、链路争用和激活上限。DualPipe 风格结果目前在模拟器内，MindSpeed 实跑覆盖原生 Megatron 交错流水线。 |
| 隔离补丁与权重验收 | `rsi.sandbox`、`rsi.dgm`、`rsi.weights` | 评估调用方提供的 CPU PPO 补丁及候选树，用可信模型配置和 tokenizer 接收合规的 safetensors 分片。候选的隔离 NPU 训练仍受设备访问限制。 |

## 参考执行示例

### 模型结构与物理成本驱动的 RSI

新增 **[真机反馈驱动的模型自进化](reports/model-evolution/README.md)**：按阶段、卸载与并行布局更新残差，逐轮验证并选择性能/显存预测器；支持 OOM 下界、模型版本记录及 `python -m rsi evolve` 导入已完成实验。6 轮数据回放中 step MAPE **5.68% → 5.03%**，显存 MAE **6.08 → 6.55 GiB**；尚未证明整体预测或搜索更优。

详见[建模公式、边界与完整用法](reports/physics-model.md)，输入示例为 [Qwen3.5 模型/脚本/硬件画像](examples/physics-qwen35.json)。模型区分 MoE 总参数与激活参数，分别计算 actor/ref/rollout 的分片与驻留，包含重计算、CPU Adam、GQA KV 复制和线性注意力状态。

```bash
# 仅建模与提出下一轮候选，不启动训练。
python -m rsi.physics_search plan \
  --context examples/physics-qwen35.json \
  --baseline reports/high-order-evidence/reference.json \
  --output /tmp/physics-proposal.json
```

RSI 每轮预测阶段耗时与显存，再用已完成实验校正残差和选点。排序未通过验证时，用实测参数变更和快配置邻域引导测量，并保留随机探索。`campaign --space` 支持受审计的 TP/PP/EP、microbatch 等执行参数空间，训练前检查最终配置是否与建模输入一致。低并发误判、显存误拒和同预算随机对照的实测分析及命令见 [RSI 搜索诊断](reports/rsi-search-diagnosis.md)。

`physics campaign --auto-evolve` 按实测瓶颈持续调整选点，达到吞吐目标后用同 prompt 批次复测确认。运行命令、暂停恢复和诊断预算见[自动诊断与迭代](docs/closed-loop.md#自动诊断与迭代)。

`rsi diagnose` 支持分析现有运行和 CANN 导出。`--bottleneck-search` 在自动迭代中启用可审计的策略分配。见[瓶颈驱动训练寻优](docs/bottleneck-engine.md)。

`rsi source-audit` 检查源码绑定，`physics plan --minimum-admissible` 在启动前核对安全候选数量。见[源码感知与真机留出验证](docs/source-aware-p0.md)。

`rsi event-graph` 仿真执行依赖与资源占用，`rsi experience` 归档封存训练证据，`rsi code-review` 核对候选代码的资格与训练证据。见[事件仿真与进化证据](docs/event-graph-and-evolution.md)。

`rsi diagnose --event-trace` 支持实际观测区间与依赖回放，`--bayesian-search` 启用可选后验主动学习，`rsi efficiency` 输出实测 Pareto 前沿，`rsi benchmark --paired` 输出配对置信区间。见[veRL 运行数据驱动寻优](docs/runtime-search-upgrade.md)。

[随机组历史回放](reports/physics-replay/random/replay.md)和[高阶组历史回放](reports/physics-replay/high_order/replay.md)保留预测与实测差距。当前画像仍包含未测量的 GEMM/HBM 效率和驻留先验。新增 [6 轮真机对照](reports/physics-live/README.md)：物理 RSI 在 **48.36 分钟**找到 **+1.82%**，但未达到 +3%；历史随机在 **69.89 分钟**达到 **+7.03%**。按 ≥3% 收益目标和共同算力预算，随机搜索更优。新版最佳由模型排序选中，但预测误差仍高于常数基线；跨时段、单 seed 的结论仅供探索。代码修改方向会输出为 profiling 建议，不自动重写未经验证的训练源码。

### 1. 环境、数据和训练

已验证容器为 `wucong_1201`，对应 verl `d831e7e4`、Megatron `571370c`、MindSpeed `257b8545`。`scripts/run.sh` 加载 CANN Toolkit 和 ATB，补齐镜像中 NVRX 的版本元数据。登录宿主机后，将 `VERL_RSI_DIR` 设为容器内可访问的项目路径。以下训练、推理和测试命令在容器内执行。

```bash
VERL_RSI_DIR=/path/to/verl-rsi
docker exec -it -w "$VERL_RSI_DIR" wucong_1201 bash

export VERL_RSI_RAY_ROOT=/dev/shm/rsi-ray
bash scripts/run.sh -m rsi.data \
  --source /mnt/share/datasets/gsm8k --output /data/verl-rsi/datasets

bash scripts/run.sh -m rsi.launch \
  --model /mnt/weight/Qwen3-30B-A3B --data /data/verl-rsi/datasets \
  --devices 8,9,10,11,12,13,14,15 --output /data/verl-rsi/single-example \
  --steps 2 --response 64 --cpu-adam \
  'actor_rollout_ref.actor.checkpoint.save_contents=[model]'
```

数据预处理从训练集固定划出 128 题用于候选筛选，`holdout.parquet` 单独保存 `test_old.jsonl` 的 1,319 题。用以下命令评估本例保存的 checkpoint。

```bash
bash scripts/run.sh -m rsi.launch --data /data/verl-rsi/datasets \
  --devices 8,9,10,11,12,13,14,15 --output /data/verl-rsi/single-holdout-example \
  --validation holdout.parquet --evaluate --exploit \
  --resume /data/verl-rsi/single-example/global_step_2
```

### 2. PBT

```bash
bash scripts/run.sh -m rsi.population --data /data/verl-rsi/datasets \
  --output /dev/shm/verl-rsi-pbt-example \
  --groups 0,1,2,3,4,5,6,7 8,9,10,11,12,13,14,15 \
  --generations 2 --interval 2 --checkpoint-gib 57 \
  --estimators grpo rloo rloo_vectorized --accuracy-tolerance 0.02 \
  --launch-arg=--response --launch-arg=128
```

每代写入 `plan.json`、`results.json` 和 `champion.json`。在准确率容差内优先选择吞吐较高的供体。换供体的成员以变异后的超参重新建立优化器，超参未变的幸存成员可用 `--keep-elite-optimizer` 完整续跑优化器、调度器和 RNG。失败成员默认在本代结束后串行重试一次，可用 `--serial-retries` 调整。用同一组参数和输出目录加 `--resume-run` 恢复已有实验。

模型 checkpoint 实测约 57 GiB。上例两成员两代预计占约 228 GiB，再预留日志和临时空间。`/dev/shm` 是共享内存文件系统，其空间和持久性受宿主运行环境限制。需要复用首代时，用 `--bootstrap founders.json` 传入按设备组排序的条目，例如 `{"directory":"/path/to/trial","parameters":{"lr":1e-6,"kl":0.001,"clip":0.2,"normalize":true}}`。trial 目录需有匹配同一模型、数据和验证子集的完整 checkpoint 与 `metrics.jsonl`。

### 3. 训练性能、编排和 PPO 内核

```bash
bash scripts/run.sh -m rsi.perf train --data /data/verl-rsi/datasets \
  --output /data/verl-rsi/perf-train-example --devices 8,9,10,11,12,13,14,15 \
  --generations 3 --width 3 --steps 4 --memory-objective hbm --hbm-cap-gib 60 \
  --profile-baseline --profile-candidates 2 --profile-final --profile-ranks 0 7

ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/run.sh -m rsi.kernel \
  --evolve-rounds 4 --width 2 --output /data/verl-rsi/ppo-kernel-example.json

bash scripts/run.sh -m rsi.schedule --data /data/verl-rsi/datasets \
  --output /data/verl-rsi/schedule-example --devices 8,9,10,11,12,13,14,15 \
  --evolve-rounds 3 --width 3 --steps 3 --repetitions 2 --workload-seed 42 \
  --kernel-report /data/verl-rsi/ppo-kernel-example.json
```

- `rsi.perf train` 跳过第 1 步计吞吐。`--hbm-cap-gib` 约束采样整卡显存峰值，`--memory-gib` 约束 actor allocator 保留峰值。过快的峰值可能落在采样间隔之间。默认使用完整验证集与留出集，`--val-samples N` 可限制烟测题数。留出数据和种子与筛选阶段独立。
- `--profile-candidates N` 为最多 N 个 Pareto 父本采集独立剖面。`--trace DIR --trace-scope JSON --link-reference JSON` 可带同口径参考值导入已有剖面。全 rank Level2 采集可能占数十 GiB。
- `--kernel-search ROUNDS` 可在 `rsi.perf train` 中自动运行内核搜索，`--kernel-report` 可复用既有报告。内核报告通过后，训练搜索还会检查 actor 实际启用候选。`rsi.launch --ratio-clip` 能单独试验 FP32 dual-clip 实现。
- `rsi.schedule --candidate interleaved-group-4` 可单独测量指定交错候选。实际运行参数支持 `--pipeline-group 4` 和 `--pipeline-overlap off|steady|all`。分组至少包含 PP 个 microbatch，尾组为空或至少包含 PP 个 microbatch。`search.json`、`selection.json` 和 `confirmation/` 保存选择与复测，可用 `selected_launch_args` 重跑。

以下命令分别运行链路探针和分析已有剖面。

```bash
ASCEND_RT_VISIBLE_DEVICES=8,9 bash scripts/run.sh -m torch.distributed.run \
  --standalone --nproc-per-node=2 -m rsi.bandwidth --sizes-mib 4 32 128

bash scripts/run.sh -m rsi.bandwidth --trace /path/to/cann-profile
```

#### 对比同口径的带宽

CANN transport 活跃带宽用 `Transit Size ÷ Transit Time` 计算，H2D 用有字节数的设备拷贝任务时长计算。分别采集参考与被测的 CANN trace，再为各自的行填写 scope。没有匹配 scope 的行保留实测 GB/s。HCCL 算法带宽、NUMA 探针的 NPU event 带宽和物理链路忙碌率各有独立口径。

```bash
bash scripts/run.sh -m rsi.bandwidth --trace /path/to/reference-profile \
  --scope reference-scope.json > reference-rates.json
bash scripts/run.sh -m rsi.bandwidth --trace /path/to/workload-profile \
  --scope workload-scope.json --reference reference-rates.json > bandwidth-comparison.json
```

使用无 scope 的报告确认 profiler 文件相对路径与实际通道名。下例的设备、消息和次数需替换为采集值。通信匹配有序设备列表、rank、collective 类型、组、数据类型、消息大小、次数和并发，还校验 trace 实测的 transport 字节分布。H2D 匹配源 NUMA、目的设备、pinned 与 async 状态、大小分布和并发。对来源或并发未知的 profiler 行可只保留原始速率。

```json
{
  "communication": {
    "analysis.db": {
      "HCCS": {
        "hardware": "ascend-host-a",
        "devices": ["node-a/8", "node-a/9"],
        "rank": 0,
        "concurrency": 1,
        "operations": [{"name": "allreduce", "dtype": "fp32", "group": [0, 1], "bytes": 134217728, "count": 8}]
      }
    }
  },
  "h2d": {
    "ascend_pytorch_profiler_0.db": {
      "hardware": "ascend-host-a",
      "source_numa": 2,
      "destination": "node-a/8",
      "pinned": true,
      "async": true,
      "sizes_bytes": [[33554432, 8]],
      "concurrency": 1
    }
  }
}
```

#### 按拓扑搜索 rank 和 CPU/NUMA 放置

`rsi.hardware.HardwareBackend` 统一设备清单、HBM 采样、H2D 探针、互联排序和 rollout 设备次序约束。Linux CPU/NUMA、搜索和 AB/BA 验证共用同一套流程。当前实现为 `ascend`。适配器根据 `npu-smi` 表头选择 910B/910C 常见的 `Chip Logic ID` 或 950 的 `NPU ID`，将 HBM 容量、采样显存和互联统一归到逻辑设备。芯片标识、产品编号、固件和链路标签保留驱动原值。H2D 探针需要 CANN 内存注册接口，缺少接口时拓扑文件仍可生成并记录探针失败原因。设备标识的单测覆盖三种输出格式，实机证据见实验表。[vLLM Ascend 的设备寻址说明](https://docs.vllm.ai/projects/ascend/en/v0.23.0/developer_guide/Design_Documents/cpu_binding.html)

```bash
bash scripts/run.sh -m rsi.topology --backend ascend --devices 8,9,10,11,12,13,14,15 \
  --output /data/verl-rsi/hardware/topology.json --measure-h2d --h2d-mib 32

bash scripts/run.sh -m rsi.perf train \
  --placement-search /data/verl-rsi/hardware/topology.json \
  --base-config /path/to/selected-training-config.json \
  --data /data/verl-rsi/datasets --output /data/verl-rsi/placement-example \
  --devices 8,9,10,11,12,13,14,15 --steps 5 --response 64 --repeats 2 --seed 44 \
  --placement-variants rank cpu preferred combined --placement-cores 12 \
  --val-samples 32 --work-tolerance 0.03 --accuracy-tolerance 0.032 \
  --memory-objective hbm --hbm-cap-gib 60
```

- `topology.json` 记录逻辑 NPU、物理卡与芯片、PCI BDF、卡间链路、可用 CPU 核和内存节点。PCI NUMA 未知时，`--measure-h2d` 使用逐 NPU、逐源 NUMA 的注册内存异步拷贝测定，先核验页归属。
- 搜索固定 TP、PP、EP、rollout TP、重计算和卸载设置。不同候选分别改变 rank 顺序、CPU 掩码、优先内存节点或组合。可显式加入 `bind` 和 `interleave`。`--placement-cores 0` 按节点分配可用物理核，给出多个数值时分别测量。CANN 要求每个 rollout 副本内的设备编号升序，候选生成时会满足这个条件。
- Ray 训练 worker 在模型与优化器初始化前应用掩码与策略，并记录实际 rank、设备、CPU 掩码、内存策略和首次触页的节点。缺少任何 actor rank 的证据会拒绝该次测量。CPU/内存策略覆盖训练 worker，rollout 服务进程保持原有 CPU 策略。
- 每个候选用同一设备组、同一 seed 做串行 AB/BA。工作量、留出准确率、HBM 与最小增益门槛通过后才能入选。`placement-search.json` 列出候选与跳过原因，候选目录下的 `placement.json` 与 `paired-comparison.json` 记录计划和测量。可从 `selection.json` 取参数重跑，或在原命令后加 `--resume-run`。

#### 已有 Ray 集群上的跨机 rank 候选

在每台机器采集 `topology.json` 后，创建节点清单。每条记录包含 `node_id`（Ray 随集群启动分配的 ID）、`topology`（相对清单的路径）和 `devices`（该节点启动 Ray 时的 NPU 顺序）。集群的 NPU 节点需要与清单一致，设备数量相同，并使用共享路径上的项目、数据、模型和输出目录。

```bash
bash scripts/run.sh -m rsi.placement --cluster /shared/nodes.json \
  --base-config /shared/training-config.json --output /shared/cluster-plans --width 3

bash scripts/run.sh -m rsi.launch --ray-address auto \
  --placement /shared/cluster-plans/cluster-placement-1.json \
  --data /shared/datasets --model /shared/model --output /shared/cluster-trial \
  --tp 2 --pp 2 --ep 4 --rollout-tp 4 --steps 4 trainer.save_freq=-1
```

计划器返回若干连续 host rank 块的候选。可用 `--fabric` 传入同一跨机测试的 `{"benchmark":"hccl-same-size","links":[{"left":"Ray 节点 ID","right":"Ray 节点 ID","gb_s":20}]}` 数据辅助排序。启动后按计划排列 Ray placement group，并核验每个 rank 的实际节点与 NPU。候选排序属于拓扑估计，跨机逐个运行后的吞吐才可用于选型。

#### 配对复核入选的训练配置

用 `--paired` 在同一组 NPU 上把指定候选与基线分开复核。每对两次运行使用同一 seed，下一对换 seed 并反转运行次序。吞吐用稳态各步的总 token 数除以总步时与卡数，排除首个预热步和最后的评估步。每对分别执行 token 工作量、留出准确率和 HBM 门槛，且都须达到 `--min-gain` 才会采纳。

```bash
bash scripts/run.sh -m rsi.perf train --paired \
  --data /data/verl-rsi/datasets --output /data/verl-rsi/perf-paired-example \
  --devices 8,9,10,11,12,13,14,15 \
  --candidate-config /data/verl-rsi/perf-smoke.7uNkmx/train-v2/selected-config.json \
  --steps 5 --response 64 --repeats 2 --seed 44 --val-samples 32 \
  --work-tolerance 0.03 --accuracy-tolerance 0.032 --memory-objective hbm --hbm-cap-gib 60
```

`paired-comparison.json` 记录每对的运行顺序、稳态原始步号、token、耗时、吞吐和通过情况。`selection.json` 保存最终裁决。中断后可用原参数加 `--resume-run` 复用已完成的运行。

### 4. 推理与多步 agent 回放

用真实流量的搜索集与留出集替换下例的合成工作负载，可按到达时间、请求长度和突发做配对比较。JSONL 每行需要 `arrival_ms`、`prompt` 和 `max_tokens`，可选 `input_tokens` 辅助估算队列成本。`after` 引用同一 `workflow` 内前序请求的 `id`。子请求在计划到达时间和全部前序完成时间的较晚时刻入队。回放使用固定 prompt，动态 tool call 和把父请求实际输出写进子 prompt 由外部 agent 提供。

```json
{"id":"plan","workflow":"incident","arrival_ms":0,"prompt":"Summarize this incident log.","max_tokens":128}
{"id":"review","workflow":"incident","after":["plan"],"arrival_ms":5,"prompt":"Review this recorded summary.","max_tokens":32}
```

```bash
bash scripts/run.sh -m rsi.perf infer --output /data/verl-rsi/perf-infer-example \
  --devices 8,9,10,11 --concurrency 4 --context 1024 \
  --workload /data/verl-rsi/perf-agent.gaTOqI/search.jsonl \
  --confirm-workload /data/verl-rsi/perf-agent.gaTOqI/holdout.jsonl \
  --generations 3 --width 3 --ngram \
  --ttft-ms 3000 --e2e-ms 5000 --workflow-ms 8000 --min-slo-fraction 0.95
```

输出包含 tokens/s、requests/s、同时满足 TTFT 与 E2E SLO 的 goodput、P95 TTFT、P95 TPOT、P99 E2E、P99 排队延时、P99 workflow 和调度线程 CPU 时间。推理搜索的 SLO 数值按业务填写。训练和推理共用 `archive.json`、`pareto.json`、`selection.json`、`selected-config.json` 与 `--resume-run`。入选的训练 `launch_args` 可传给 `rsi.launch`，推理的 `server_command` 启动所选 vLLM 配置。用 `--base-config selected-config.json --generations 0` 在另一条工作负载上复测同一套服务和队列配置。小样本下 P99 接近最大延时。

### 5. 流水线模拟

```bash
trace=$(mktemp /tmp/verl-rsi-pipeline.XXXXXX.json)
cat > "$trace" <<'JSON'
{
  "placement": [0, 0, 1, 1],
  "placements": [[0, 1, 1, 0]],
  "durations": [{"F":3,"I":3,"W":2}, {"F":3,"I":3,"W":2},
                {"F":3,"I":3,"W":2}, {"F":3,"I":3,"W":2}],
  "communication": {"F":0.2, "I":0.3},
  "overlap_fraction": 0.7
}
JSON
python3 -m rsi.pipeline_search "$trace" --discover
```

`F`、`I`、`W` 分别是前向、输入梯度和权重梯度。输入统一使用同一时间单位，并提供链路开销与 F/I 重叠比例。模拟器输出候选时间线和 makespan。

### 6. 隔离补丁与受信权重评估

补丁裁决和 DGM 候选树在远端宿主机运行。候选在只读、无网络、无 NPU 的低权限容器中执行，再由宿主做独立数值裁决。复用已通过的 `pipeline.py` 可建立下一代。

```bash
cd /path/to/verl-rsi
python3 -m rsi.sandbox --patch /path/to/first.patch \
  --image quay.io/ascend/verl:latest-vllm-a3-ubuntu \
  --output /data/verl-rsi/candidate-example

python3 -m rsi.dgm --proposals /path/to/proposals.json \
  --image quay.io/ascend/verl:latest-vllm-a3-ubuntu \
  --output /data/verl-rsi/dgm-example --budget-seconds 240
```

清单格式为 `[{"id":"candidate-01","parent":"baseline","patch":"first.patch"}]`，补丁路径相对于清单。`archive.json` 保存父版本、预算、接受或拒绝状态。受信评估容器接收候选模型时可运行：

```bash
bash scripts/run.sh -m rsi.weights --candidate /path/to/candidate-hf \
  --output /data/verl-rsi/trusted-model-example

bash scripts/run.sh -m rsi.launch --data /data/verl-rsi/datasets \
  --model /data/verl-rsi/trusted-model-example --validation holdout.parquet --evaluate \
  --output /data/verl-rsi/trusted-holdout-example

bash scripts/run.sh -m unittest discover -s tests
```

权重验收检查分片大小、名称、形状和 dtype，保留可信基础模型配置和 tokenizer，写入校验哈希。独立评估只加载验收后的权重。

## 实验与数据总表

表内产物路径均相对于远端 `/data/verl-rsi/`。除注明的 CPU 裁决与模拟外，训练和推理数据来自 Ascend。训练吞吐统一标为 tokens/s/NPU，推理吞吐是服务总输出 tokens/s。结果只适用于该行的工作负载、样本和设备。小样本的 `0/8` 只用于烟测门槛。

训练稳态配对中，交错流水线候选在两个 seed、两种运行次序下分别提升 **12.72%** 和 **17.59%**，配对增幅中位数为 **15.16%**。每对两臂的稳态 token 数完全相同，采样 HBM 峰值约增加 **0.25 GiB**。四次运行的 32 题留出得分均为 **0/32**，因此该对照支持吞吐结论，模型训练后的质量还需单独评估。

| 类别 / 实验 | 条件与比较对象 | 结果 | 判定 / 远端证据 |
|---|---|---|---|
| 训练启动与显存诊断 | 早期 8 卡基线 01–05 | 01 在 Hydra 配置覆盖时失败。02 在 HCCL 归约时设备 OOM。03 和 05 在首次 Adam 状态分配时设备 OOM。04 报设备 ID 错误。 | 修正配置和 Ray 的本地设备编号，随后换用 CPU/BF16 Adam。`baseline-01.log` 至 `baseline-05.log` |
| 单步基线与 checkpoint | 8 卡 TP4/EP8/PP1，CPU Adam 06 对 BF16 Adam 07 | **0.6250 → 0.6490 tokens/s/NPU**，均为 **3/16**，模型 checkpoint 各约 **57 GiB**。CPU 基线含保存共 697.99 秒。 | 两组闭环完成。单步吞吐包含保存成本。`baseline-{06,07}/metrics.jsonl` |
| PBT 两代 | 两个 8 卡成员，第二代从 baseline-07 继承，trial 00 对 trial 01 | **2.284 对 1.911 tokens/s/NPU**，筛选 **4/16 对 2/16**。胜者 LR `8e-7`、KL `0.0012`、clip `0.16`，关闭 GRPO 方差归一化，梯度范数 **0.527**。 | trial 00 重试完成，校验 **18,867** 个张量。`pbt-smoke/generation-002/results.json`、`pbt-winner-layout.log` |
| PBT 全量留出 | 胜者、供体和另一成员，1,319 题，greedy，响应上限 128 | **251/1319（19.03%）对 249/1319（18.88%）和 249/1319（18.88%）**。 | 胜者比供体多答对 2 题。`holdout-pbt-{winner,donor,trial01}/metrics.jsonl` |
| PBT 首代复用及额外并发 | 复用两个真实首代 checkpoint；另跑两个并行 trial | 复用成功并产出 champion。额外并发在初始 Megatron → vLLM 权重传输报 **HCCL EI0006 ALLGATHER**。 | 并发复跑未产可比吞吐。`evolution-stage.wEKSTX/pbt-founder-replay/champion.json`、`evolution-stage.wEKSTX/pbt-parallel-attempt/` |
| BF16 Adam 编排 | 8 卡、2 步、各候选一次。基线、micro-batch 2、PP2/TP2 | **4.978 / 5.748 / 5.817 tokens/s/NPU**，分别 **4/16、2/16、4/16**。 | PP2/TP2 相对基线约 **+16.9%**，通过本轮质量门槛。micro-batch 2 未通过。`schedule-smoke-02/measurements.json` |
| BF16 Adam 分卡 | 4 卡训练 + 4 卡 rollout，2 步试验 | 完成独立 rollout、权重同步和反向，BF16 Adam 更新时设备 OOM。 | 未产出可比较的第二步数据。`schedule-smoke-02/` |
| CPU Adam 分卡 | 8 卡共置对 4 训练 + 4 rollout，2 步、各一次 | **3.081 → 3.785 tokens/s/NPU**，验证 **3/16 → 2/16**。 | 分卡完成端到端运行，质量门槛未过。`schedule-split-cpu/measurements.json` |
| 原生 Megatron VPP 调度表 | MindSpeed 环境中比较 group 2 和 group 4 | 两张调度表各覆盖 **16 项**，执行顺序改变。 | 验证 VPP 分组实际接通原生运行时。`evolution-stage.wEKSTX/native-table-mindspeed.log` |
| 原生 VPP 早期试跑 | 2 步，未固定验证子抽样的 seed | 基线 **4.002**，VPP 候选 **4.444 tokens/s/NPU**。 | 运行路径验证完成，配对比较见下两行。`schedule-native-vpp-confirmed/round-001/measurements.json` |
| 原生 VPP 配对筛选 | 同 8 卡，seed 42，2 步取第 2 步，基线对 TP2/PP2/VPP2、group 4、steady overlap | **4.19056 → 4.76856 tokens/s/NPU（+13.8%）**，均 **0/8**。 | 并发基线遇宿主 Ray OOM。续跑复用成功候选并补齐基线。`schedule-native-vpp-seed42/search.json` |
| 原生 VPP 同 seed 串行确认 | 同 8 卡、同 seed，先运行候选，再运行基线，2 步 | **4.20297 → 4.74415 tokens/s/NPU（+12.88%）**，均 **0/8**。 | 采纳 TP2/PP2/VPP2、group 4、steady overlap。`schedule-native-vpp-seed42/{selection.json,confirmation/measurements.json}` |
| 训练自动寻优筛选 | 8 卡，CPU Adam，TP4/PP1/EP8 对 TP2/PP2/EP4/VPP2 group 4 steady。seed 42、响应 64、2 步取第 2 步 | **4.1646 → 4.7482 tokens/s/NPU（+14.01%）**。HBM **35.29 → 35.54 GiB**，actor 保留 **31.64 → 31.88 GiB**。均 **0/8**。 | 通过筛选。`perf-smoke.7uNkmx/train-v2/archive.json` |
| 训练自动寻优留出 | 上行相同配置，`holdout.parquet`，seed 43，抽 8 题 | **3.6267 → 3.9981 tokens/s/NPU（+10.24%）**，均 **0/8**。 | 采纳交错流水线候选。`perf-smoke.7uNkmx/train-v2/selection.json` |
| 训练稳态配对 A→B | 8 个相同 Ascend NPU，seed 44，先运行基线再运行候选。TP4/PP1/EP8 对 TP2/PP2/EP4/VPP2、group 4、steady overlap。相同 CPU Adam、rollout TP4、响应上限 64，5 步取第 2–4 步 | 两臂均 **6,822 token**。**222.19 → 197.13 s**，**3.838 → 4.326 tokens/s/NPU（+12.72%）**。HBM **35.30 → 35.54 GiB**，留出均 **0/32**。 | 配对门槛通过。`train-paired.Enuqt5/results/paired-comparison.json` |
| 训练稳态配对 B→A | 上行相同配置和设备，seed 45，反序先运行候选再运行基线 | 两臂均 **7,020 token**。基线到候选 **226.49 → 192.61 s**，**3.874 → 4.556 tokens/s/NPU（+17.59%）**。HBM **35.29 → 35.54 GiB**，留出均 **0/32**。 | 两对均通过 3% 最小增益及质量、工作量和显存门槛，采纳候选。`train-paired.Enuqt5/results/{paired-comparison.json,selection.json}` |
| CPU Adam 部分卸载 | 8 卡 TP4/PP1/EP8，CPU 卸载 100% 对 50%，seed 42，2 步取第 2 步 | **4.242 → 4.320 tokens/s/NPU（+1.84%）**，HBM **35.29 → 57.62 GiB**，actor 更新 **24.97 → 21.72 s**，均 **0/8**。 | 端到端增益低于 3%，保留 100%。`perf-agent.gaTOqI/train-half-adam/{archive.json,selection.json}` |
| 通信与拷贝探针 | NPU 8、9，128 MiB | pinned H2D **49.74–50.38 GB/s**，HCCL all-reduce 算法带宽 **93.63–93.94 GB/s**。 | 独立合成探针。`perf-smoke.7uNkmx/links.log` |
| 训练通信和 H2D 画像 | CANN Level2，8 ranks | H2D 活跃带宽 **44.55–58.08 GB/s**，HCCS 活跃带宽 **36.58–38.28 GB/s**，collective 事件内累计等待 **93.5%–97.0%**。 | 活跃带宽和探针算法带宽口径不同。`perf-smoke.7uNkmx/workload-bandwidth.json` |
| 拓扑与 NUMA pinned H2D | 8 个逻辑 NPU × 8 个 CPU NUMA，32 MiB，CANN stream event | **64/64** 组合取得结果，**16.18–23.99 GB/s**。拓扑显示同卡 `SIO` 和跨卡 `HCCS_SW`。 | 每组先核验页归属，再测异步拷贝。`topology-final.IotcRu/topology.json` |
| 硬件后端回归 | Ascend 容器，真实拓扑与 HBM，单 NPU 的 8 个 NUMA 源，另合成双节点计划 | **35 项单测通过**。实机采集 **8 NPU、8 NUMA、64 GiB HBM/NPU**，最新 H2D 后端 **8/8** 组合成功。双节点 Hydra 配置生成通过。 | `topology-backend.z3fnOe/{tests-final.log,topology-v2.json,hbm.log,probe-final.json,compose-checks.log}` |
| 硬件放置稳态配对 A→B | 8 个逻辑 NPU，seed 44，TP2/PP2/EP4/VPP2、CPU Adam、rollout TP4、响应上限 64，4 步取第 2–3 步。默认放置对 rollout 副本 rank 调整与每 rank 12 个物理核、NUMA `preferred` | 两臂均 **4,650 token**。**126.11 → 116.51 s**，**4.609 → 4.989 tokens/s/NPU（+8.24%）**。HBM **35.54 → 35.54 GiB**，留出均 **0/8**。 | 该对通过门槛，8 个训练 rank 均报告所请求的 CPU 和内存策略。`topology-final.IotcRu/results/combined-12/paired-comparison.json` |
| 硬件放置稳态配对 B→A | 上行相同配置和设备，seed 45，先运行组合候选，再运行默认放置 | 两臂均 **4,544 token**。基线到候选 **129.33 → 114.28 s**，**4.392 → 4.970 tokens/s/NPU（+13.17%）**。HBM 均约 **35.54 GiB**，留出均 **0/8**。 | 两对中位增幅 **10.71%**，均通过 3% 最小增益、工作量、留出与显存门槛。入选 `combined-12`。`topology-final.IotcRu/results/{combined-12/paired-comparison.json,selection.json}` |
| PPO 早期前后向微基准 | 3 个 NPU 形状，比对 `single_clamp` 与参考实现 | 最慢形状仍有 **1.1306×** 加速。 | 前后向校验通过。`kernel-selection.json` |
| PPO 进化与留出形状 | 实际 NPU 上两组种子，独立 loss/梯度校验 | 两次均选中 `select-mul`，留出形状最差 **1.06574× / 1.04951×**。 | 微基准通过。`evolution-stage.wEKSTX/kernel-npu.json`、`evolution-stage.wEKSTX/kernel-npu-repeat.json` |
| PPO CPU 对照 | 内核同类搜索在 CPU 上运行 | 选中 `split-mul`，复测加速 **1.0×**。 | CPU 对照运行完成。`evolution-stage.wEKSTX/kernel-cpu.json` |
| PPO 性能寻优微基准 | NPU 0，独立性能寻优实验 | `select-mul` 留出最差 **1.061×（+6.1%）**。 | 前后向校验通过。`perf-smoke.7uNkmx/kernel/kernel.json` |
| PPO 端到端试验 | 候选进入真实训练，和另一运行共享宿主资源 | Ray 宿主 OOM，权重传输阶段结束，未产完整训练指标。 | 端到端收益待验证。`schedule-native-vpp-confirmed/round-001/candidate-01/rep-0/train.log` |
| 推理准入 | NPU 8–11，TP4，并发 4，12 请求。FIFO 对短请求优先、堆、100 ms 老化 | **115.49 → 112.96 tokens/s**，TTFT P95 **1380.29 → 1414.06 ms**，E2E P99 **1626.43 → 1663.77 ms**，输出哈希 **12/12** 一致。 | 保留 FIFO。`perf-smoke.7uNkmx/infer/{archive.json,selection.json}` |
| 多步 agent 派发 | NPU 8–11，TP4，并发 4。8 个 workflow、24 请求。轮询对事件驱动 | 均生成 **704 token**。**176.53 → 165.92 tokens/s**，TTFT P95 **2489.01 → 2624.75 ms**，E2E P99 **3103.18 → 3297.20 ms**，workflow P99 **3882.90 → 4153.11 ms**，调度 CPU **18.06 → 2.79 ms**，输出哈希 **20/24** 一致。 | 保留轮询。`perf-agent.gaTOqI/agent-infer/{archive.json,selection.json}` |
| 流水线模拟 | 合成 trace，探索 V 形放置、拆分反向和 F/I 重叠 | 早期 **140.5 → 111.1**，后续 **140.5 → 109.1** 时间单位，后续最优放置 `[0,1,0,1]`。 | 模拟结果。`pipeline-evolution.json`、`evolution-stage.wEKSTX/pipeline-simulation.json` |
| DGM 候选树与预算 | 低权限 CPU 容器，240 秒、1 秒预算 | 240 秒接受正确补丁、拒绝错误补丁、跳过错误父代的后继。1 秒运行在首个正确补丁后停止。 | CPU 独立裁决及预算验证完成。`dgm-smoke/archive.json`、`dgm-budget-final-{1,240}/archive.json` |
| DGM 隔离 NPU 探针 | 低权限容器、Ascend ACL 探针 | 设备枚举报 **EL0020**，`/dev/devmm_svm` 打开被拒。 | 候选隔离 NPU 训练受设备访问阻塞。`sandbox-npu-acl.log` |
| 运行时与回归验证 | Ascend 容器中的最终部署版本 | **27 项单测通过**。Hydra 组合确认优化器卸载比例 `0.5`，vLLM 参数检查确认 EP、投机解码和 chunked prefill 参数可用。 | `perf-agent.gaTOqI/{deployed-tests-final.log,compose-half.log,vllm-fields.log}` |
| Qwen3.5 固定算法与工作量筛选 | 16 NPU，geo3k，prompt 1024 / response 2048，train/mini-batch 32、micro 1、rollout n=5；代码不变。actor 参数常驻 + rollout 显存预算 0.4 + block 重计算 12 层 | **133.00 → 139.74 tokens/s/NPU，+5.07%**。稳态 token 数偏差 **-0.029%**；HBM **53.23 → 56.51 GiB**。 | `qwen35.Za3b8x/continuation-screen.json`；完整候选表见[实验报告](reports/qwen35-fixed-performance.md)。 |
| Qwen3.5 反向顺序复测 | 相同配置先运行候选，再运行新基线；每组 4 步，比较第 2–3 步 | 新基线 **134.76**，候选 **140.16 tokens/s/NPU，+4.01%**；两次增益中位数 **4.54%**。HBM **53.01 → 56.92 GiB**。全部训练成功退出，3,119 个源码/配置文件指纹一致。 | [复测与配置示例](reports/qwen35-fixed-performance.md)；短窗口性能结果，尚未验证长期收敛。 |
| v3 高阶 RSI / 随机搜索真机对照 | 2026-12-10，16 NPU，单 seed，两组各 6 次，独立冷启动，新基线 132.961 | 随机最佳 **142.314（+7.03%）**；高阶最佳 **137.561（+3.46%）**；OOM 分别 **2/6、3/6**。共同实际算力下随机领先 **3.57 个收益百分点**。 | [全部候选、预测误差与成本](reports/high-order-live.md)；本轮未证明高阶模型更优，赢家来自随机探索。 |
| 物理建模 RSI / 历史随机 6 轮 | 2026-12-10，16 NPU，相同 23 种候选，新跑基线 133.860 和 6 次候选；不导入历史反馈 | 新版最佳 **136.303（+1.82%）**，候选累计 **48.36 min** 出现；6 轮 **108.02 min**，1 次 OOM。随机在 **69.89 min** 达到 **+7.03%**。共同预算下时间平均最佳提升 **0.93% vs 2.05%**。 | [完整表格、诊断和原始证据](reports/physics-live/README.md)；7 次运行核验通过，新版未达到 +3%，随机更优。 |

仍需实测 EP、n-gram 投机解码和不同 prefill 预算在代表性流量下的收益。完整训练质量评估可使用 1,319 题留出集。

## RSI 自动闭环与搜索能力对照

### 候选评分公式

本节为保留的 **v1** 评分；新增 **v2** 的可行性过滤、交互模型和成本排序见下节。为保持旧实验含义，命令默认仍为 v1，运行新版须显式指定 `--policy-version v2` 并使用新输出目录。

当前 `rsi` 和 `rsi-memory` 使用固定权重的启发式评分，选择尚未尝试且分数最高的配置。冷启动只使用本轮观测，经验组另外使用兼容的历史记录。随机组采用无放回随机抽样，固定规则组按预先确定的顺序执行，不使用此公式。实现见 [`Policy.propose`](rsi/search_policy.py)。

$$
S(x)=\widehat G(x)-P_{\mathrm{OOM}}(x)+E(x)+B(x)
$$

四项依次为预测收益、OOM 风险惩罚、探索奖励和瓶颈阶段奖励。**这是决定下一次测什么的排序分数，不是预期吞吐增幅，也不是最终验收分数。**

对于候选配置 $x$ 与记录 $i$，令 $d_i$ 为两份配置字段并集中取值不同的字段数，各字段等权；相似度权重和总支持度为：

$$
w_i=c_i\exp(-1.3d_i),\qquad U=\sum_i w_i
$$

| 任务兼容情况 | 兼容性权重 $c_i$ |
|---|---:|
| 完整任务描述相同 | 1.0 |
| 算法、精度或后端缺失/不匹配（完整描述不同的任务） | 0，不使用 |
| 其他兼容任务 | 0.15 起；模型、硬件、卡数、序列、batch 每匹配一项加 0.1，最高 0.65 |

同任务下，差 1、2、3 个字段的权重约为 0.273、0.074、0.020。只有 `ok` 和 `oom` 记录参与评分，超时、配置错误和基础设施失败不作为收益或 OOM 经验。跨任务记录只是软先验，仍需目标任务实测。

$$
\widehat G(x)=\frac{\sum_{i:\mathrm{ok}}w_i\operatorname{clip}(g_i,-0.25,0.25)}{U+0.2}
$$

合格实验的 $g_i=T_i/T_{\mathrm{baseline}}-1$，其中 $T$ 为稳态吞吐。当前 [`qwen35_search`](rsi/qwen35_search.py) 对运行成功但工作量、reward 或显存门槛不合格的实验记为 $g_i=-0.25$；策略读取的记录若未提供 `gain`，默认取 0。收益在评分时截断到 ±25%。分母的 0.2 使证据不足时预测向零收缩；OOM 记录也计入 $U$，会同时稀释正向收益预测。

$$
P_{\mathrm{OOM}}(x)=0.12\frac{\sum_{i:\mathrm{oom}}w_i}{U+0.2},\qquad
E(x)=\frac{0.015}{\sqrt{1+U}}
$$

OOM 项是相似失败记录带来的软惩罚，不是 OOM 概率或禁止尝试的硬约束。探索项鼓励测量历史支持较少的配置，无经验时为 0.015；它不是经过校准的统计置信区间。

$$
B(x)=0.002\times N_{\mathrm{匹配字段}}
$$

瓶颈取最近一次观测中耗时最大的有效阶段，没有观测时使用基线。相对基线的修改满足以下条件时，每个字段加 0.002：

- 瓶颈为 `gen`：字段名包含 `.rollout.`。
- 瓶颈为 `update_actor`：字段名同时包含 `.actor.` 与 `recompute`。

其他阶段不加分；只判断修改是否涉及该阶段，不判断修改方向是否有利。最近一次失败若没有阶段数据，则阶段为 `unknown`，不回退到最近一次成功实验。并列分数使用带 seed 的随机打乱打破平局。每轮 `proposal-NNN.json` 保存各候选的总分、分项和参考证据；`evidence` 列表只展示权重大于 0.05 的记录，但较小权重仍参与计算。

例如：只有一条同任务成功经验，与候选差一个字段，实测收益 5%，没有 OOM 或阶段奖励，则 $U\approx0.2725$，预测收益约 0.0288，探索奖励约 0.0133，总分约 **0.0421**。其中含探索奖励，不能解读为预计提升 4.21%。

最终采纳依据独立的实测门槛：本轮 Qwen3.5 协议要求状态 `ok`、指标有限且吞吐为正、token 工作量偏差不超过 5%、reward 降幅不超过 0.03、物理 HBM 不超过 64 GiB；有效配置进一步要求吞吐提高至少 3%。四步训练用第 2–3 步计算稳态吞吐，不能替代长期收敛或独立留出质量评估。

当前权重不会自行学习更新，字段距离未区分参数影响，显存余量、OOM 失败阶段、通信/H2D 和单次实验成本尚未直接进入此评分。阶段奖励只提供粗粒度方向；同任务经验复用和反馈改变选择也不能单独证明搜索策略优于随机。下述实测对照保留了这一限制。

### v2：可行性、参数交互与实验成本

新增 [`search_policy_v2.py`](rsi/search_policy_v2.py)，通过 `--policy-version v2` 启用。v1 算法保留，旧实验数据和结果不改写；v2 尚未完成新的真机对照。

- **先判断可行性**：采集设备 OOM 的局部 traceback，区分参数加载、rollout 和 actor update；证据不足或阶段冲突记为 `unknown`。同任务、同 rollout TP 下，根据卸载、KV 预算与 block 重计算方向推导不可行区域。跨任务记录不建立硬边界；未知阶段只排除完全相同的已知设备 OOM 配置。成功记录若反驳某条边界，该边界停用并记录冲突。被排除的候选不会因探索奖励再次入选。
- **学习参数组合**：将重计算方法和层数合为一个类别，使用卸载、KV 预算、重计算、TP 四个维度的主效应与全部六组两两交互，拟合带正则化的收益模型。每轮用已测数据重新拟合，不读取未选候选的结果，也不再给“改了 rollout 参数”无方向的阶段奖励。
- **结合成本并保留探索**：用同任务实际尝试耗时拟合成本，包括成功、失败与超时；以收益、模型不确定度和软 OOM 风险计算效用，再按相对基线耗时排序。20% 概率在未被排除的候选中均匀探索。随机探索不越过硬边界；没有可选配置时保存 `exhausted.json` 并停止该组，报告会重建决策验证停止原因。

详细公式、边界假设、证据要求和局限见 [v2 策略说明](reports/search-policy-v2.md)。这些边界是当前 Qwen 适配器内的保守推断，不是精确的显存容量模型；未被排除不代表保证可运行。硬件拓扑、通信带宽和 H2D 尚未成为该收益模型的输入。

```bash
# 新版真机对照：新目录、独立基线；保持与 v1 相同的四组和候选空间。
python -m rsi.qwen35_search \
  --stage "$STAGE" --output "$STAGE/policy-v2-seed17" \
  --experience reports/search-policy-evidence/experience-next.json \
  --policy-version v2 --trials 6 --timeout 1500 --seed 17

# 仅做历史有限表回放，不启动训练；旧记录缺少阶段/成本时不补造。
python -m rsi.search_replay --evidence reports/qwen35-evidence \
  --output /tmp/rsi-v2-replay --policy-version v2 --seeds 100 --trials 3
python -m unittest discover -s tests -p 'test_search_policy*.py' -v
```

已完成 20 项搜索相关测试及 100 个 seed 的历史有限表回放，结果存于 [v2 回放](reports/search-policy-v2-evidence/replay.json)。回放仅查询 6 个历史配置，使用显式的合成单位成本；它不能验证真实算力节省、阶段边界收益或证明新版优于随机。下述 24 次真机结果仍全部属于 v1。

### v3：高阶、数值与物理特征模型

2026-12-10 真机对照已完成：16 NPU，单 seed `20261210`，两组各 6 次，全部计入失败成本。**本轮随机搜索优于高阶 RSI，未证明高阶模型预测更准或搜索更有效。**

| 对象 | 最佳 tokens/s/NPU | 相对新基线 | 成功 / OOM | 候选 NPU·小时 |
|---|---:|---:|---:|---:|
| 新基线 | 132.961 | — | 1 / 0 | 单独计 5.270 |
| 随机搜索 | 142.314 | +7.03% | 4 / 2 | 26.324 |
| 高阶 RSI | 137.561 | +3.46% | 3 / 3 | 24.161 |

共同实际算力截面为 24.161 NPU·小时，随机搜索仍领先 **3.57 个收益百分点**。高阶组最佳配置来自 `epsilon_feasible` 随机探索，当时为一阶模型；四阶模型仅在该组最后一次尝试启用，且该次 OOM。高阶组成功样本上的预测 MAE 为 **3.234 个百分点**，高于恒零预测的 **2.388**。单 seed、短训练窗口均不支持统计显著结论。

完整数据见 [12 次候选及预测误差大表](reports/high-order-live.md)、[CSV](reports/high-order-trials.csv)、[结果 JSON](reports/high-order-evidence/report.json) 和 [原始证据包](reports/high-order-evidence/raw-evidence.tar.gz)。源码/启动器指纹检查与 13 次运行（含基线）的独立指标核验均通过。基线和候选记录耗时合计 3.485 小时、55.755 NPU·小时。

新增 [`search_policy_v3.py`](rsi/search_policy_v3.py)：最高四阶 ANOVA 交互核，KV/重计算层数/TP 的数值相似度，以及模型结构、HBM、H2D 和通信探针特征。观测足够后，每轮仅用本策略已有结果的留一验证，在 36 组交互阶数、核尺度和正则强度中选择模型；小样本可保留低阶模型。可行性过滤后，用成本归一化预期改进排序并保留 20% 随机探索。

独立入口 [`high_order_benchmark`](rsi/high_order_benchmark.py) 对比冷启动高阶模型与均匀随机搜索，运行前封存预测、交错执行、完整计入失败成本。随机组有不影响抽样的影子预测模型；报告同时比较实际搜索收益与前瞻预测误差。详细公式、特征口径和实验限制见 [高阶模型说明](reports/high-order-model.md)。一个 seed 只支持探索性比较，不构成统计显著或跨硬件迁移证明。

```bash
# 在原训练容器内运行；保留原 PYTHONPATH，使用独立源码与新输出目录。
# context 来自 search_context 对模型配置、真实拓扑和带宽探针的汇总。
python -m rsi.high_order_benchmark \
  --stage "$STAGE" --output "$STAGE/high-order-seed20261210" \
  --context /path/to/measured-context.json --seed 20261210 \
  --trials 6 --timeout 1500 --total-seconds 17500
```

### 自动闭环与实测对照

新增 `rsi.qwen35_search`：瓶颈采集 → 候选评分 → 完整配置/代码指纹审计 → 真机实验 → 反馈更新。`rsi.search_policy` 保存并继承收益、OOM 边界和配置组合经验；`rsi.search_report` 对比随机、固定规则、冷启动 RSI 和继承经验 RSI 的最佳吞吐、首次有效配置次数、OOM 比例及实际算力。

当前严格适配器冻结 Qwen3.5/geo3k 的算法、序列、所有 batch 和训练/推理代码。历史回放与真机结果分开，继承已知最优配置只算同任务复用；跨模型/硬件迁移效果尚未验证。完整协议、执行命令、限制和证据见 [RSI 搜索闭环与对照](reports/search-policy-loop.md)。

已完成 24 次真机候选实验：每组 6 次、每次 1,500 秒上限、16 NPU，单组预算上限 40 NPU·小时。共同新基线为 **132.541 tokens/s/NPU**；有效配置要求合格吞吐提升至少 3%。

| 策略 | 最佳吞吐 tokens/s/NPU | 相对基线 | 首次有效配置 | OOM | 实际 NPU·小时 |
|---|---:|---:|---:|---:|---:|
| 随机搜索 | 137.617 | +3.83% | 第 5 次 | 4/6 | 21.610 |
| 固定规则 | 137.565 | +3.79% | 第 5 次 | 3/6 | 23.924 |
| 冷启动 RSI | 134.520 | +1.49% | 未找到 | 2/6 | 26.479 |
| 经验 RSI | 139.353 | +5.14% | 第 1 次 | 2/6 | 26.243 |

**本轮没有证明冷启动 RSI 优于随机或固定规则。** 经验组更早复现了历史优胜配置，支持同任务经验复用；尚不能证明跨模型、跨硬件迁移或统计显著优势。每组均完成 6 次；在共同实际算力截面 21.610 NPU·小时处，最佳吞吐与上表一致。四组实际合计 98.256 NPU·小时，共同基线另计 5.305；历史学习成本不包含在内。

完整 24 次大表、显存、reward、耗时和预算口径见[实测报告](reports/search-policy-live.md)，结论与未达成项见[验收清单](reports/search-acceptance.md)。两份反事实决策审计确认性能反馈与 OOM 反馈确实改变下一轮候选，但不把这项审计当作吞吐收益证明。

```bash
# 在原训练容器内执行新一轮；STAGE 保存原始脚本与基线。
# 原 run-arm.sh 会 source CANN 和 ATB 环境；输出目录必须是新目录。
python -m rsi.qwen35_search \
  --stage "$STAGE" --output "$STAGE/new-policy-campaign" \
  --experience reports/search-policy-evidence/experience-next.json \
  --trials 6 --timeout 1500 --seed 17

# 只复核本轮已有证据，不启动训练。
mkdir -p /tmp/rsi-search-evidence
tar -xzf reports/search-policy-evidence/search-live-evidence.tar.gz -C /tmp/rsi-search-evidence
python reports/search-policy-evidence/verify_raw_metrics.py /tmp/rsi-search-evidence
python -m rsi.search_report /tmp/rsi-search-evidence/policy-benchmark-v3 \
  --output /tmp/search-policy-live
```

`experience-next.json` 保留 6 条历史记录和 24 条本轮记录，包含任务描述、配置、结果与来源。新任务只能将兼容经验作为软先验，并重新建立基线实测；当前严格适配器不会自动适配另一模型或硬件。
