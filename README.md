# verl-rsi

在 Ascend 上运行 Qwen3-30B-A3B 强化学习和性能进化。verl 负责 RL，`model_engine=megatron` 使用 MindSpeed 训练，vLLM 负责 rollout 和独立推理。实验结构参考 OpenRSI 和 OmniRSI，保留候选、实测数据、裁决和入选配置。

## 当前支持的功能

| 功能 | 入口 | 当前范围 |
|---|---|---|
| 单次 RL 训练和评估 | `rsi.data`、`rsi.launch` | GSM8K 数据准备、训练、checkpoint 恢复、独立留出评估。可选 CPU Adam、NPU BF16 Adam 和 NPU FP32 Adam，显存需求由拓扑和工作负载决定。 |
| PBT 超参进化 | `rsi.population` | 多设备组并行训练，按验证分数和吞吐选择供体，继承模型与数据游标，扰动 LR、KL、clip、GRPO 方差归一化和 advantage estimator。支持复用首代、断点续跑、失败成员串行重试。完整优化器状态续跑适用于超参未变的幸存成员，已有单测覆盖。 |
| 训练性能寻优 | `rsi.perf train` | 搜索 TP、PP、EP、VPP、P2P 重叠、micro-batch、rollout TP、重计算、参数卸载及 CPU Adam 的 25%／50%／75%／100% 卸载比例。以吞吐和显存构建 Pareto 前沿，按有效 token 与验证分数裁决。 |
| 编排进化 | `rsi.schedule` | 比较共置、异步共置和独立 rollout 资源池。支持原生 Megatron VPP 的 microbatch 分组及 P2P 重叠，记录生成、更新和权重同步等阶段耗时。 |
| 通信和 H2D 画像 | `rsi.bandwidth`、`rsi.perf train` | HCCL all-reduce、pinned H2D 探针和 CANN Level2 SQLite/JSON 解析。候选自己的画像可指导后代，吞吐裁决使用独立的无 profiler 运行。 |
| PPO 内核进化 | `rsi.kernel`、`rsi.launch --policy-kernel` | 搜索等价裁剪表达式，用独立公式校验 loss 和反向梯度，并做多形状和留出复测。训练路径上 FP32 输入可执行候选，低精度走 verl 原实现。训练端到端收益仍待确认。 |
| 推理与多步 agent 调度 | `rsi.perf infer` | 搜索 TP/DP、MoE EP、并发上限、chunked prefill token 预算和可选 n-gram 投机解码。支持 FIFO、带老化的短请求优先、扫描/堆队列、轮询/事件派发及多步依赖回放。按贪心输出哈希、token 工作量、吞吐、goodput 和长尾裁决。 |
| 流水线发现模拟 | `rsi.pipeline_search --discover` | 搜索阶段放置、F/I 重叠及 W 拆分，考虑依赖、链路争用和激活上限。DualPipe 风格结果目前在模拟器内，MindSpeed 实跑覆盖原生 Megatron 交错流水线。 |
| 隔离补丁与权重验收 | `rsi.sandbox`、`rsi.dgm`、`rsi.weights` | 评估调用方提供的 CPU PPO 补丁及候选树，用可信模型配置和 tokenizer 接收合规的 safetensors 分片。候选的隔离 NPU 训练仍受设备访问限制。 |

## 参考执行示例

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
- `--profile-candidates N` 为最多 N 个 Pareto 父本采集独立剖面。`--trace DIR` 可复用已有剖面，`--link-ceilings JSON` 提供同口径的链路参考 GB/s。全 rank Level2 采集可能占数十 GiB。
- `--kernel-search ROUNDS` 可在 `rsi.perf train` 中自动运行内核搜索，`--kernel-report` 可复用既有报告。内核报告通过后，训练搜索还会检查 actor 实际启用候选。`rsi.launch --ratio-clip` 能单独试验 FP32 dual-clip 实现。
- `rsi.schedule --candidate interleaved-group-4` 可单独测量指定交错候选。实际运行参数支持 `--pipeline-group 4` 和 `--pipeline-overlap off|steady|all`。分组至少包含 PP 个 microbatch，尾组为空或至少包含 PP 个 microbatch。`search.json`、`selection.json` 和 `confirmation/` 保存选择与复测，可用 `selected_launch_args` 重跑。

以下命令分别运行链路探针和分析已有剖面。

```bash
ASCEND_RT_VISIBLE_DEVICES=8,9 bash scripts/run.sh -m torch.distributed.run \
  --standalone --nproc-per-node=2 -m rsi.bandwidth --sizes-mib 4 32 128

bash scripts/run.sh -m rsi.bandwidth --trace /path/to/cann-profile \
  --reference /path/to/link-ceilings.json
```

参考文件采用 `{"HCCS": 40, "H2D": 50}` 格式，数值是示例。按拓扑、传输类型和数据规模选择同口径参考值。HCCL 算法带宽和 CANN 活跃链路带宽各有统计口径，H2D 缺少字节数的事件只统计耗时。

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
| CPU Adam 部分卸载 | 8 卡 TP4/PP1/EP8，CPU 卸载 100% 对 50%，seed 42，2 步取第 2 步 | **4.242 → 4.320 tokens/s/NPU（+1.84%）**，HBM **35.29 → 57.62 GiB**，actor 更新 **24.97 → 21.72 s**，均 **0/8**。 | 端到端增益低于 3%，保留 100%。`perf-agent.gaTOqI/train-half-adam/{archive.json,selection.json}` |
| 通信与拷贝探针 | NPU 8、9，128 MiB | pinned H2D **49.74–50.38 GB/s**，HCCL all-reduce 算法带宽 **93.63–93.94 GB/s**。 | 独立合成探针。`perf-smoke.7uNkmx/links.log` |
| 训练通信和 H2D 画像 | CANN Level2，8 ranks | H2D 活跃带宽 **44.55–58.08 GB/s**，HCCS 活跃带宽 **36.58–38.28 GB/s**，collective 事件内累计等待 **93.5%–97.0%**。 | 活跃带宽和探针算法带宽口径不同。`perf-smoke.7uNkmx/workload-bandwidth.json` |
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

仍需实测 EP、n-gram 投机解码和不同 prefill 预算在代表性流量下的收益。完整训练质量评估可使用 1,319 题留出集。
