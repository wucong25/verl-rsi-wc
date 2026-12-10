# RSI 配置搜索：闭环、经验继承与对照

本轮将原先人工选候选、手工运行的 Qwen3.5 性能实验接入自动控制器。训练、推理及模型代码保持冻结；搜索器只改变白名单中的运行配置。这是反馈驱动的配置进化，尚不是能修改自身搜索代码的递归自改系统。

## 自动闭环

`python -m rsi.qwen35_search` 完成以下过程：

1. 对既有 verl、GRPO 启动脚本、vLLM、MindSpeed-Bridge 源码建立指纹；先实测一份所有策略共用的新基线。
2. 读取上一轮 generation、actor update、old-log-prob、reference 时间，识别当前耗时最大的阶段。这是阶段级线索，不把它当作通信或 H2D 根因的证明。
3. 生成白名单参数的组合候选；RSI 根据相似配置收益、OOM 反馈、历史经验和探索项重新排序。每轮保存完整排序、预测收益、风险惩罚、参考记录及选中配置。
4. 运行原脚本的 `--cfg job --resolve`，与原基线完整配置比较。算法、reward、精度、序列长度、所有 batch、优化器语义、数据等字段变化即拒绝。Hydra 自动传播的字段也检查实际值。
5. 启动四步训练，采集真实 token 数、step 时间、训练 reward、物理 HBM 峰值和阶段时间。只用第 2–3 步计算稳态吞吐。
6. 保存成功、OOM、超时、配置错误或无效测量；将结果反馈给下一轮。不会把超时或配置错误当作 OOM 经验。每次尝试占预算。

策略算法在 `rsi/search_policy.py`：按配置差异计算相似度，用兼容性加权的历史收益预测候选表现，以 OOM 邻域惩罚降低高风险候选的优先级，保留低支持度候选的探索机会。反馈能改变下一轮顺序；它不是调用外部 LLM 或固定顺序执行参数列表。参数权重是当前版本的固定设计，不宣称搜索算法本身已自我改进。

当前严格适配器有 23 个候选：参数卸载开关 × KV 预算 0.6/0.4 × uniform1/block1/block12 重计算 × rollout TP8/4，去掉基线。固定规则组按改动维度数量排序。所有组使用同一空间；不搜索 micro-batch、优化器精度等会违反本任务约束的选项。

### 反馈是否真的改变了决策

当前真机 campaign 另保存两份决策审计 `feedback-audit.json` 和 `feedback-oom-audit.json`。先以已保存的自身观测重建冷 RSI 的实际排序，核对与原 proposal 完全一致；再保持随机数状态、候选空间及已尝试集合不变，仅把最近一次结果替换为不携带收益/OOM 经验的 timeout，比较选择：

| 决策 | 使用实际反馈 | 隐去最近反馈 | 审计结果 |
|---|---|---|---|
| 冷 RSI 第 2 次 | 参数常驻 / KV0.4 / uniform1 / TP4 | 参数常驻 / KV0.6 / uniform1 / TP8 | 排序及选择改变 |
| 冷 RSI 第 4 次 | 参数卸载 / KV0.4 / uniform1 / TP8 | 参数卸载 / KV0.6 / block1 / TP8 | 排序及选择改变 |

第一项核对性能反馈，第二项核对 OOM 反馈。它们说明测量结果确实参与下一轮决策，排除“只记录日志但仍执行固定列表”的情况。反事实分支没有重新训练，不计入真机实验次数，也不能单凭这项审计断言反馈带来了吞吐提升；收益仍由完整同预算对照判断。

## 经验继承

`experience.json` 保存模型、硬件容量、卡数、算法、精度、序列长度、batch、数据集和代码指纹，以及配置、吞吐收益、显存峰值、失败类型、测量来源。已导入的经验包括：

| 经验 | 既有测量 | 后续用途 |
|---|---|---|
| 参数常驻且 KV=0.6 | OOM，约 63.98 GiB | 降低相近组合优先级 |
| block1 重计算 | 首次 actor update OOM，约 63.86 GiB | 避免重复盲试相同激活显存方向 |
| 参数常驻 + KV=0.4 | 136.18 tokens/s/NPU，56.32 GiB | 候选组合的正向软先验 |
| block12 | 136.90 tokens/s/NPU，53.23 GiB | 支持保守减少重计算的方向 |
| rollout TP4 | 124.99 tokens/s/NPU，端到端下降约 6.02% | generation 更快不能替代整体收益 |
| 参数常驻 + KV=0.4 + block12 | 两次对照提升约 5.07%/4.01% | 下次任务的优先复测候选 |

任务完全一致时标记为 **same-task reuse**。更换模型/硬件时只作为降权软先验；算法、精度或后端不匹配则不继承。导入经验不会把目标任务标记为已成功，也不会跳过实际测量。`experience-next.json` 累积本轮观测，下一任务可继续导入。

目前只有一个模型/硬件任务的真实经验。**跨模型、910B/910C/950 之间的迁移效果尚未实测**。策略核心可接收新任务描述，但当前 `qwen35_search` 适配器严格绑定此 16 卡 Qwen3.5/geo3k 任务；新任务应建立独立基线和约束适配器，不能仅修改经验文件中的硬件名称冒充迁移实验。

## 对照协议

四组分别为：均匀随机无放回搜索、预先固定顺序搜索、无历史的 RSI、带历史的 RSI。同一个 seed 中各组独立运行，互不读取其他组的新结果；按轮交错执行以减小时间漂移的影响。已完成的实验结果只供原策略续跑，不跨策略复用测量。

用户在首个候选尚未完成时，将真机预算增加为每组 6 次候选尝试、单次 1,500 秒上限，训练占用 16 张卡，即每组候选预算上限 40 NPU·小时。原始 3 次计划、预算请求和迁移记录均保留；原结果及已消耗算力继续计入，不重跑基线。代码检查、启动、失败、清理的实际耗时计入记录；进程终止及收尾可能产生少量超时宽限。共同基线成本单列。历史经验的原始总耗时缺失，不能声称计入历史成本后总算力仍完全相等。

在任何 RSI 训练开始前，审查发现阶段偏好的子串匹配误将 `actor_rollout_ref.actor` 视为 rollout。修复为精确的 `.rollout.` 角色匹配，新增回归测试，并在首个随机实验结束后停止原控制器。修复不改变随机采样或训练执行，因此保留新基线及该随机实验，直接以 6 次预算建立修复后的协议。`migration.json` 记录原始证据的哈希和训练源码一致性；搜索代码也纳入新协议的指纹校验。历史回放已使用修复后的评分重新生成。

比较指标包括：

- 最佳合格吞吐及相对新基线的收益。
- 第几次找到有效配置；未找到记为空，不伪造为“第 4 次”。
- OOM 比例、其他失败类型、实际 NPU·秒。
- 按尝试次数和实际算力累计的 best-so-far 曲线。
- 以各组实际消耗的最小值为共同算力截面，只比较该时点前已完成的实验结果。
- 多个独立搜索 seed 的配对收益差；少于 3 个 seed 不生成 bootstrap 区间。

合格配置必须满足实际 token 工作量偏差不超过 5%、训练 reward 降幅不超过 0.03、物理 HBM 不超过 64 GiB 且无 OOM；“有效配置”再要求吞吐提高至少 3%。这些短窗口条件不能证明长期收敛或留出集质量保持。

继承组已经见过历史最优配置，因此其首轮成功首先说明经验复用有效，不能单独证明 RSI 的新配置发现能力。固定规则、随机和冷启动 RSI 才用于考察新实验预算内的搜索表现。策略设计参考了既有实验，单任务、单 seed 的实测对照也只属于初步证据。

## 执行示例

在项目目录中导入历史数据并回放：

```bash
python -m rsi.search_replay \
  --evidence reports/qwen35-evidence \
  --output reports/search-policy-evidence --seeds 100 --trials 3
python -m unittest discover -s tests -p test_search_policy.py -v
```

回放仅查询 6 个已有结果，100 个 seed 是搜索随机性重复，**不是重新运行 100 次训练**。它使用相同查询次数，不能对齐缺失的真实历史耗时。未测配置不插值、不伪造结果。详见 `search-policy-evidence/replay.json` 的 `limits`。

在已有训练容器内，使用保留原始环境的项目工作目录；不要覆盖容器的 `PYTHONPATH`：

```bash
# STAGE 为已保存原始 baseline、run-arm.sh 和 mindspeed-bridge 的实验目录。
# 原 run-arm.sh 会 source 两个 CANN/ATB set_env.sh。
python -m rsi.qwen35_search \
  --stage "$STAGE" --output "$STAGE/policy-benchmark" \
  --experience reports/search-policy-evidence/experience.json \
  --trials 6 --timeout 1500 --seed 17

# 完整结束后生成大表格、曲线数据和预算统计。
python -m rsi.search_report "$STAGE/policy-benchmark" \
  --output reports/search-policy-live
```

重复同一命令会校验协议并跳过已写入 observation 的实验。存在控制器文件锁时拒绝第二个控制器；发现未完成的实验目录时停止，要求先核对仍在运行的进程和已消耗预算，避免静默重复训练。运行进程带唯一环境标识，清理限定于该实验；不会调用全局 `ray stop`。

已有 3 次协议完整结束后，可用同一命令的 `--trials 6 --extend-budget --budget-reason user_requested_six_trials` 续跑；预算修订保存到 `budget-amendments/`。只有次数增加被允许，seed、候选空间、单次超时、代码指纹和经验文件必须保持一致。此前的 OOM 和失败尝试也继续占用次数与算力。

每个策略保存 `proposal-NNN.json` 和 `trial-NNN/observation.json`；每个 trial 保存完整 resolved 配置、约束审计、日志和 HBM 统计。`protocol.json` 冻结空间、代码指纹、预算和经验文件哈希；`summary.json` 是中间状态，`complete.json` 才表示控制器结束。最终报告拒绝混合不同预算/协议或重复 seed，也拒绝把未完成实验作为完整对照发布。

## 当前证据状态

历史回放及约束/隔离/反馈/续跑测试已完成。真机对照已完成 24 次候选实验，各组 6 次；详见 [完整实测表格](search-policy-live.md) 和 [验收清单](search-acceptance.md)。训练与搜索源码重新计算指纹一致，全部 resolved 配置复审通过；24 次原始指标与记录匹配，11 次 OOM 均保留日志依据。

冷 RSI 最佳收益 +1.49%，随机 +3.83%，固定规则 +3.79%；本轮没有证明冷 RSI 搜索能力提高。经验 RSI 首轮复现 +5.14%，说明同任务经验复用有效，但单个 seed 不能证明统计显著优势，也不能证明跨模型或跨硬件迁移。未追加候选或更改评分权重来改变本轮胜负。

完整证据包为 `search-policy-evidence/search-live-evidence.tar.gz`，保留原始 metrics、显存采样摘要、resolved 配置、proposal、observation、协议、迁移来源、两份反馈审计和最终审计。`experience-next.json` 保存 30 条记录，供后续任务导入。复核命令见 README。
