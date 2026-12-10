# 模型结构、启动配置与反馈驱动的 RSI

本版提供**分阶段物理成本模型 + 在线残差校正 + 可恢复的真机候选闭环**。它不替换历史 v1/v2/v3 实验。[新版 6 轮真机验证](physics-live/README.md)最佳提升 **1.82%**，历史随机最佳 **7.03%**；按 ≥3% 收益目标和共同算力预算，新版未优于随机搜索。历史回放与新增真机结果分别保存。

## 输入与硬件抽象

入口为 `rsi.physics_search`；公式实现位于 `rsi/physics_model.py`，反馈与决策位于 `rsi/physics_policy.py`。

| 输入 | 读取方式 | 如何影响模型 |
|---|---|---|
| 模型结构 | `config.json` / `text_config`；逐分片读取 safetensors header，不加载权重张量 | 逐层共享参数、路由专家参数、top-k、embedding/head、GQA、混合注意力层、线性注意力状态 |
| 最终启动配置 | Hydra **已解析** JSON/YAML，拒绝未展开插值；不执行 shell 解析脚本 | actor TP/PP/EP/ETP、SP、独立 ref 布局、动态 token microbatch、重计算、卸载、CPU Adam 比例、rollout TP/PP、KV预算、并发 |
| 硬件画像 | JSON 数值与来源，不按 910B/910C/950 名称硬编码性能 | 卡数、容量、形状相关有效算力、HBM/H2D/D2H、collective 类型/组大小/消息大小/placement |
| workload | baseline 的平均 prompt/response、脚本 batch 与 rollout n | 每步 token、prefill/decode、并发与波次数、计算和 KV 工作量 |
| runtime 假设 | 显式 JSON 字段 | 通信重叠、长尾、MoE不均衡、allocator/workspace、cache/weight驻留、CPU优化器耗时 |
| 历史反馈 | 配置、状态、分阶段秒数、整步秒数、整卡峰值、可选阶段峰值 | 残差校正、误差门控、OOM风险、预算成本、下一轮方向 |

示例 `examples/physics-qwen35.json` 的参数清点来自真实 Qwen3.5-35B-A3B 的 **14 个 safetensors header**：40层，其中10层 full attention、30层 linear attention，256专家/top8，KV头2，head_dim256。模型存储字节数为71,903,655,008。附有每个 header 的 SHA256。

示例的 compute=100 TFLOP/s、HBM=800 GB/s、D2H=H2D、重叠/驻留/工作区参数是**未测量的初始假设，不是芯片规格或实测**。H2D和16-rank all-reduce来自已有探针；其他组和 collective 使用明确标记的代理。更换硬件需重新测量并更新画像，不能只替换芯片名称。

## 分阶段性能模型

同步共置路径的关键阶段为 `gen + old_log_prob + ref + update_actor + weight_sync + other`。`gen`内部拆分prefill/decode，汇总时不重复累加。异步流水线的关键路径不是这个求和式，需要另一种 schedule adapter。

每个计算区段使用：

\[
T=\max(F/C_{eff},D_{HBM}/B_{HBM})\,(1+\text{bubble})
+(1-o_c)T_{comm}+(1-o_h)T_{host}+T_{other}
\]

- `C_eff`优先查接近当前矩阵形状的BF16 GEMM实测；没有时使用显式标量先验并告警。普通GEMM不能证明grouped-MoE效率。
- MoE计算采用共享参数加`top_k / experts × 专家参数`，存储采用全部专家。attention二次项和线性注意力状态计算单独计入。
- actor的前向、反向和重计算近似为`(3 + recompute_fraction) × forward FLOPs`；block按本PP stage重算层数比例，uniform重算全部前向，但checkpoint分组影响激活保存量。
- 动态microbatch使用token上限，推导每个minibatch的microbatch数；普通非交错PP的气泡近似`(PP-1)/microbatches`。不冒充VPP/DualPipe模拟。
- 通信分别估算TP all-reduce、EP all-to-all、DP reduce-scatter、PP send/recv和权重重分片。`T_comm = calls × (latency + payload / algorithm_bandwidth)`；已经是算法带宽时**不再乘ring bus系数**。输出不称作物理链路利用率。
- 卸载显式产生H2D/D2H；CPU Adam比例与“阶段间优化器卸载”区分。后者不代表actor update期间优化器状态消失。
- 推理实例数为`cards/(rollout_TP × rollout_PP)`。用KV/状态容量和`max_num_seqs`限制每实例并发，推导waves；TP增大可能减少实例数。
- decode的MoE权重访存使用批次触达专家比例`1-(1-top_k/experts)^batch`，区别于每token的激活计算量。长尾由显式系数表征，尚无逐请求队列模拟。

每个阶段输出FLOPs、HBM字节、roofline两项、未重叠通信/主机传输、气泡和总秒数，便于定位误差。

## 分阶段显存模型

内部用bytes，输出GiB。整步峰值取各阶段、各PP stage最大值，不把各阶段峰值相加：

\[
M_{peak}=\max_{stage,rank}\sum_j M_{stage,rank,j}
\]

| 部分 | 建模方式 |
|---|---|
| 共享权重 | 每层参数按TP分片、PP分层；embedding与head按首尾stage分配 |
| 专家权重 | 按EP×ETP分片；专家DP与共享DP分开计算 |
| 梯度和优化器 | 明确dtype字节数、distributed optimizer状态分片、CPU Adam比例和阶段间卸载 |
| 激活 | token microbatch、SP、活跃MLP展开量、PP同时在途microbatch、重计算保存边界/临时激活 |
| rollout KV | 只对full-attention层计算；KV头数低于TP时考虑复制，不能总是除以TP |
| 混合注意力状态 | linear-attention的FP32 recurrent矩阵和卷积状态，独立于每token KV |
| KV预算 | `gpu_memory_utilization`是整个推理引擎预算，先减权重/workspace/graph，再得到cache预算 |
| 共置驻留 | actor/ref/rollout权重、cache释放/保留比例、forward logits、reshard buffer |
| 未解析部分 | workspace、allocator reserve、额外vision/MTP参数，以显式系数和不确定性记录 |

输出阶段包括参数加载、rollout、actor update、old log-prob、reference和权重同步。不同PP布局共置时使用stage最大值，尚未逐rank模拟所有驻留关系。激活和workspace是可校正的解析近似，不是allocator级精确预测。

**整卡峰值只校正整卡峰值。** 不会将一次整步HBM峰值伪造成各阶段实测。可选反馈`stage_hbm_gib`必须来自按阶段对齐的整卡采样；actor allocator的allocated/reserved不等于整卡HBM，不应填入这个字段。

## 反馈怎样改变下一步

1. 每次训练之前保存完整proposal，包括模型输入、预测、风险、排序和优化方向。
2. 成功运行用各阶段`log(actual/predicted)`残差校正耗时，用`actual-predicted`校正峰值；整体step实测用于对齐阶段总时间。
3. 全局残差取中位数；局部残差按物理成本相似度加权并向全局收缩。每次同时封存global、local和常数预测。
4. 至少3个运行前预测且local误差比global低10%，才启用局部模型；至少3个常数对照后仍不优于常数，则暂停模型收益排序，退回物理特征覆盖探索。
5. OOM没有虚构吞吐，也不作为精确显存需求。实测峰值是删失下界：扩大相似候选的显存不确定性；明确阶段的OOM另外提高该阶段高压力配置的风险，unknown不建立硬边界。
6. 按预计收益、风险与候选耗时排序，保留20%覆盖探索。耗时估计包含从历史推导的启动开销；实际预算包含失败尝试。该分数是启发式，不是校准过的成功概率。
7. 仅在`estimated_peak + uncertainty <= capacity - safety_margin`的候选中自动选择；全部不满足时输出需要补测显存或缩小配置，不强行训练。
8. 相对当前合格最佳配置输出各阶段预计省时、显存变化和下一步代码剖析目标，例如actor重计算、decode占用、TP通信或权重重分片。

历史必须匹配完整context fingerprint。不同硬件、模型、runtime假设不能无声复用OOM边界或校正量。更换context应显式重新整理与核验反馈。质量裁决沿用有效token±5%、reward下降≤0.03和HBM容量限制。

这是**配置候选与预测模型的自适应闭环**；代码方向是可解释的profiling建议，尚不自动重写训练源码。已有DGM/sandbox入口保持独立，不能绕过代码验收。

## 执行示例

以下plan/replay只使用标准库，不运行训练。读取YAML需要运行环境已有PyYAML。

```bash
# 新模型：读取真实结构和最终配置。template中的硬件/runtime字段需要核验。
python -m rsi.physics_search profile \
  --model /mnt/share/weights/Qwen3.5-35B-A3B \
  --resolved "$STAGE/baseline/resolved.yaml" \
  --template examples/physics-qwen35.json --output /tmp/physics-context.json

# 只生成下一轮建议，包含分阶段性能、显存组件和优化方向。
python -m rsi.physics_search plan \
  --context examples/physics-qwen35.json \
  --baseline reports/high-order-evidence/reference.json \
  --output /tmp/physics-proposal.json

# 可选微基准，需单独选择空闲设备；这里不运行训练、不加载模型、不杀进程。
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
python -m rsi.physics_probe --device npu:0 \
  --shape 8192,1024,2048 --shape 2048,1024,2048 --shape 64,2048,2048 \
  --size-mib 64 --repeats 10 --output /tmp/device-physics.json
```

微基准返回`gemm_samples`、`hbm_gb_s`、`h2d_gb_s`、`d2h_gb_s`。核对设备、CPU NUMA绑定、dtype与时间口径后更新context同名hardware字段，并保留来源。collective仍应通过对应组/placement探针补齐。不要把本机读数移植到另一种卡。

完整原始证据需要先解压（Git仓库仅保存压缩包与精选JSON）：

```bash
mkdir -p /tmp/rsi-physics-evidence
tar -xzf reports/high-order-evidence/raw-evidence.tar.gz -C /tmp/rsi-physics-evidence
# 解压目录布局与路径核对见 high-order-evidence/README.md。
python -m rsi.physics_search replay \
  --context examples/physics-qwen35.json \
  --evidence /tmp/rsi-physics-evidence --arm high_order \
  --output /tmp/physics-replay

python -m rsi.physics_search plan \
  --context examples/physics-qwen35.json \
  --baseline reports/high-order-evidence/reference.json \
  --history /tmp/physics-replay/history.json --output /tmp/physics-next.json
```

若解压后存在外层目录，`--evidence`应指向同时包含`reference.json`与`high_order/`的目录。`--space custom-space.json`可在plan和campaign中指定更宽的TP/PP/EP/microbatch空间。实时训练只接受完整Hydra路径；plan也接受归一化短字段名。

真实闭环需要**新预算**，下面是参考命令，本次实现没有执行：

```bash
# 原run-arm.sh负责source CANN/ATB；STAGE必须是既有冻结Qwen训练stage。
python -m rsi.physics_search campaign \
  --stage "$STAGE" --output "$STAGE/physics-new-run" \
  --context /tmp/physics-context.json \
  --trials 6 --total-seconds 9000 --timeout 1500 --seed 20261210
```

可用`--history`导入同context反馈；带历史的运行是warm-start，不得标成冷启动公平对照。控制器验证脚本和模型结构、冻结源码/launcher，封存proposal，统计失败成本，支持完成候选的确定性恢复；未完成候选要求核对进程与已耗预算，不能重复执行后抹掉成本。预算是训练调用累计时间上限，清理和控制器开销可能额外耗时。

默认候选空间仍是已有五个字段：参数卸载、KV预算、重计算method/layers、rollout TP。`campaign --space`可以提供训练TP/PP/EP/ETP、SP、microbatch/token上限、CPU Adam比例和推理并发等执行参数；**每个候选先compose最终Hydra配置，校验实际值与模型输入完全一致，再启动训练**。所有未授权字段差异（例如数据、算法、batch语义）会失败关闭。reference若跟随actor插值改变布局，必须将对应ref字段显式纳入候选，不能默默按另一套模型预测。

新空间示例（仅展示格式，没有真机收益证据）：

```json
[
  {"actor_rollout_ref.actor.megatron.tensor_model_parallel_size": 4},
  {"actor_rollout_ref.actor.ppo_max_token_len_per_gpu": 4096},
  {"actor_rollout_ref.rollout.max_num_seqs": 64}
]
```

CP/VPP、rollout EP、异步schedule、投机解码和不同optimizer精度需要专门adapter，目前明确拒绝或不暴露，不做无依据外推。扩展空间尚未进行新一轮真机训练，解析检查与单测不代表这些组合已经跑通。

## 验证与边界

`python -m unittest discover -s tests -p 'test_physics_search.py'`覆盖参数分片、MoE活跃计算、重计算、GQA复制、KV预算、独立ref布局、CPU Adam、GEMM测量、通信单位、OOM长trace/歧义、任务隔离、删失值、预测门控、确定性恢复和失败预算。

两份[随机组历史回放](physics-replay/random/replay.md)、[高阶组历史回放](physics-replay/high_order/replay.md)使用每个候选之前已知的数据预测该候选。**实现本身是在这些实验结束后设计的，所以不是前瞻性验证，也不是新策略与随机搜索的吞吐对照。** 当前显存和耗时误差仍明显，说明需要实测GEMM/带宽、驻留生命周期与阶段显存。旧实验结果保持原样。

本次验证：21项新测试与26项原搜索回归测试，共47项，在本地及Ascend容器的隔离目录通过。容器内额外核对了真实模型结构、tensor header与最终脚本配置；未运行新的训练或设备微基准。

| 历史轨迹 | 成功样本 | step时间MAPE | 常数基线step MAPE | 成功峰值MAE | 后续决策 |
|---|---:|---:|---:|---:|---|
| random | 4 | 7.07% | 3.05% | 6.97 GiB | 预测未通过验证，回退覆盖探索 |
| high_order | 3 | 8.17% | 3.10% | 5.60 GiB | 预测未通过验证，回退覆盖探索 |

这证明了失效保护触发，而不是证明预测准确。下一步优先补测真实形状GEMM、各通信组、驻留生命周期及阶段整卡显存，再做预算相同的前瞻性对照。
