# Qwen3.5-35B-A3B GRPO 固定工作量性能实验

日期：2026-12-09。目标脚本：[run_qwen3_5_35b_megatron.sh](https://github.com/verl-project/verl/blob/main/examples/grpo_trainer/run_qwen3_5_35b_megatron.sh)。

本轮只搜索运行配置，不修改训练、推理、算子或 RSI 实现代码。使用既有 MindSpeed-Bridge 兼容环境，基线与候选使用同一份代码。组合候选通过筛选及反向顺序复测，两次吞吐增益分别为 **5.07% 和 4.01%**，中位数 **4.54%**。建议在相同工作负载下采用下面四项配置覆盖；这仍是短窗口性能结果。

## 固定条件与口径

- 16 张 Ascend NPU，每张物理 HBM 64 GiB；同一台机器串行运行。
- 完整模型 `/mnt/share/weights/Qwen3.5-35B-A3B`，数据 `/mnt/share/datasets/geo3k/{train,test}.parquet`。
- prompt 上限 1024、response 上限 2048；train batch 32、PPO mini-batch 32、micro-batch 1；actor token budget 8192；每个 prompt 采样 5 个回答。
- GRPO、学习率 `1e-6`、KL loss 系数 `0.01`、loss、reward、采样、优化器数值精度等算法相关设置全部固定；MTP 保持关闭。
- 基线 TP2/PP2/CP1/EP8/ETP1，rollout TP8；完整解析配置逐键审计，只有明确列出的性能参数及实验输出位置可以变化。
- 所有测量统一运行 4 步；排除首步和末步，用第 2、3 步的实际 token 总数除以总步时与 16 得到 tokens/s/NPU。训练步时包含 rollout、log-prob、reference、actor 更新及同步等端到端开销。
- 性能实验统一关闭保存和周期验证，使用 console/file 日志。原生产脚本的训练轮数、保存与验证设置不因此改变。启动、数据预处理和模型加载不计入稳态吞吐。
- 筛选门槛：吞吐提升至少 3%，实际 token 总量偏差不超过 5%，稳态训练 reward 均值下降不超过 0.03，且完整运行无 OOM。短窗口 reward 只作回归信号，不证明收敛或最终质量。
- HBM 是运行全过程定时采样所得的最大单卡使用量，和 PyTorch allocator 的 reserved 指标不同；瞬时峰值可能被采样漏过。

## 实验表

除列出的变化外，均继承基线。组合项之外的单项实验互相独立。

| 候选 | 配置变化 | 稳态 token 总数 | 稳态总步时 / s | tokens/s/NPU | 相对基线 | 峰值 HBM / GiB | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | 原 NPU 配置 | 657,557 | 309.01 | 133.00 | — | 53.23 | 基线 |
| rollout-tp4 | rollout TP8 → TP4 | 654,304 | 327.18 | 124.99 | -6.02% | 52.73 | 淘汰 |
| offload-50 | CPU optimizer offload fraction 1 → 0.5 | — | — | — | — | 63.98 | 恢复 rollout KV cache 时 OOM |
| resident-actor | actor param offload=False | — | — | — | — | 63.98 | 恢复 rollout KV cache 时 OOM |
| block-one | recompute method=block，layers=1 | — | — | — | — | 63.86 | 首个 actor 更新 OOM |
| resident-kv40 | actor 参数常驻；rollout memory utilization=0.4 | 653,609 | 299.97 | 136.18 | +2.39% | 56.32 | 未达到 3% 门槛 |
| block12 | recompute method=block，layers=12 | 660,135 | 301.37 | 136.90 | +2.93% | 53.23 | 未达到 3% 门槛 |
| pp1-ep16 | 训练及 reference PP1/EP16 | 659,757 | 304.95 | 135.22 | +1.67% | 54.45 | 未达到 3% 门槛 |
| combined | resident-kv40 + block12 | 657,367 | 294.01 | 139.74 | +5.07% | 56.51 | 通过筛选 |
| combined-repeat | 相同组合配置，先运行候选 | 657,687 | 293.27 | 140.16 | +4.01%¹ | 56.92 | 通过反向顺序复测 |
| baseline-repeat | 原配置，在候选复测后运行 | 654,668 | 303.62 | 134.76 | — | 53.01 | 新基线 |

¹ `combined-repeat` 的增益相对紧随其后的 `baseline-repeat` 计算。首轮基线与组合候选之间包含其他筛选实验，因此不是连续的严格 ABBA 实验。两次对比都通过 3% 吞吐、工作量和 reward 回归门槛，四组运行均完成 4 步并成功退出。

反向复测中，候选工作量比新基线多 0.461%，reward 均值为 0.2166，新基线为 0.2334，下降 0.0169，低于预设的 0.03 回归门槛。不能据此证明长期质量不变。候选 HBM 峰值为 56.51–56.92 GiB，比对应基线增加 3.29–3.91 GiB；最大采样峰值下，物理容量仍余约 7.08 GiB，但不保证更长训练或其他工作负载不会 OOM。

组合候选相对基线的稳态工作量差为 -0.029%，训练 reward 均值为 0.2250，基线为 0.1997。阶段平均耗时如下。

| 阶段 | 基线 / s | 组合候选 / s |
|---|---:|---:|
| rollout | 68.74 | 66.70 |
| actor update | 37.16 | 34.20 |
| old log-prob | 14.89 | 13.77 |
| reference | 13.72 | 13.40 |

## 配置复现

在相同依赖、模型、数据、设备和代码快照下运行。下面通过脚本已有的参数入口覆盖配置，不编辑脚本。基线运行时不添加最后四个性能覆盖参数。不要把本轮结果外推到其他长度、batch、卡型或模型。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
cd /verl

export PYTHONPATH="/data/verl-rsi/qwen35.Za3b8x/mindspeed-bridge:${PYTHONPATH:-}"
export HF_MODEL_PATH=/mnt/share/weights/Qwen3.5-35B-A3B
export train_path=/mnt/share/datasets/geo3k/train.parquet
export test_path=/mnt/share/datasets/geo3k/test.parquet
export DEVICE=npu NDEVICES_PER_NODE=16 MTP_ENABLE=False
export TP=2 PP=2 CP=1 EP=8 ETP=1 GEN_TP=8 ALL_OFFLOAD=True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15

bash examples/grpo_trainer/run_qwen3_5_35b_megatron.sh \
  actor_rollout_ref.actor.megatron.param_offload=False \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.4 \
  actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=block \
  actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=12
```

上面保留脚本的生产训练周期。复现本次 4 步性能窗口应使用实验目录内已有的 `run-arm.sh`，它统一设置训练步数、日志、输出目录、Ray 临时路径及保存/验证频率。

## 证据

远端实验目录 `/data/verl-rsi/qwen35.Za3b8x`。

- `continuation-screen.json`：完整筛选数值。
- `confirmation-final.json`：候选先运行、新基线后运行的独立复测。
- `selection-final.json`：最终选择、两次对比、约束门槛与 OOM 候选。
- 每个候选的 `resolved.yaml`、`config-check.log`、`metrics.jsonl`、`hbm.jsonl`、`run.log`、`status.log`：解析配置、差异审计、原始指标、显存采样及退出状态。早期基线的退出状态在 `baseline.log`。
- `continuation-lock.json`：本轮开始时的代码指纹。
- `code-verification-final.json`：结束时校验 verl、GRPO 脚本目录、vLLM 和实验 MindSpeed-Bridge 共 3,119 个源码/配置文件，四个目录及目标脚本指纹全部一致。
- `/verl` HEAD：`d831e7e4ea88360649aee4d8aa29da8ec5b5cfa8`。
- 脚本 SHA-256：`cbddbfbbce37e6ff6f4cd87854b1f08c9b599f0e81804a116f403457a35774163`。

本地保留[筛选结果](qwen35-evidence/continuation-screen.json)、[反向复测](qwen35-evidence/confirmation-final.json)、[最终选择](qwen35-evidence/selection-final.json)和[代码校验](qwen35-evidence/code-verification-final.json)。本轮未搜索所有合法配置，不能声称全局最优；尚未完成长训练收敛与留出集质量验证。
