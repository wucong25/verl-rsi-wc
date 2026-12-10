# verl-rsi 架构

本版按 [OmniRSI v0.1 架构](https://github.com/verl-project/verl-rsi/blob/omni_rsi/docs/architecture.md) 的职责边界重构：搜索提出建议，controller 管理预算和恢复，评估读取实测证据，采纳独立裁决。参考链接读取失败时使用了用户提供的本地 omni_rsi 副本，文件指纹见 [reference-architecture.json](reference-architecture.json)。没有声称与远端分支当前 HEAD 完全一致。

## 运行链路

```mermaid
flowchart TD
    CLI[cli：组合入口与插件注册] --> C[controller：预算 / 恢复 / 停止 / 完整性]
    CFG[config / doctor：输入与环境检查] --> C
    C --> A[analyze：模型结构 / 配置 / 物理成本 / TASK.md]
    A --> S[search：可行性 / 收益 / 风险 / 成本排序]
    K[knowledge：同任务实测反馈 / 残差校准] --> S
    S --> P[agent：提交候选与预测，无裁决权限]
    P --> C
    C --> T[plugins.targets：verl / serving / toy]
    T --> SB[sandbox：进程入口 / 锁 / CPU 补丁隔离]
    T --> HW[plugins.hardware：Ascend / 拓扑 / 带宽 / 放置]
    SB --> RT[runtime：训练进程内 hooks 与 PPO kernel]
    T --> E[evaluate：实测状态 / 工作量 / reward / 显存]
    E --> D[adopt：相对已采纳父配置的收益]
    D --> C
    C --> R[record：协议 / 预测 / 原始结果 / 裁决 / ledger]
    R --> K
```

图中的调用由 controller 和 CLI 组合，不能据此推断 target 可以调用评估器。controller 使用 `Target`、`Evaluator`、`Goal` 协议和策略工厂，不导入具体硬件或训练插件。

## 包和职责

| 包 | 实现 | 边界 |
|---|---|---|
| `core` | `RunSpec`、`Budget`、`Target/Evaluator/Goal`、身份哈希、纯统计 | 不依赖其他 RSI 包 |
| `config` | 显式预算、任务身份、最小收益验证 | 不加载插件或训练框架 |
| `doctor` | Python、依赖存在性、CANN 环境与 stage 文件检查 | 只读；不初始化设备，不代表环境已实训合格 |
| `analyze` | tensor header/Hydra 配置解析、阶段性能/显存预测、任务简报 | 纯建模，不启动训练 |
| `search` | v1/v2/v3 和物理策略、流水线模拟 | 可用预测选择实验，不能授予采纳或发布 |
| `knowledge` | `FeedbackModel`、同 context 的历史导入、预测有效性检验 | 实测成功、OOM 删失观测和预测分别保存 |
| `agent` | `harvest` 校验提交配置与被选排名一致、复制并指纹化预测 | 当前为进程内模型/脚本提案接口；没有调用外部 coding agent |
| `evaluate` | 有序且失败即拒绝的 `CheckPipeline` | 读取 target 返回的实测结果；不读取搜索分数 |
| `adopt` | `PerformanceGoal` 相对已采纳父配置判断 | 只依赖 core；当前只产生 provisional adoption |
| `controller` | 统一物理 RSI 运行循环、预算、恢复、停止、逐轮归档 | 不直接启动进程，不导入具体 plugin |
| `sandbox` | 唯一 subprocess API、跨平台锁、协作设备租约、原 CPU Docker 验收 | 普通训练执行不等于严格账号隔离 |
| `runtime` | 进程内 NUMA/绑核 hook、PPO loss 注册及等价内核 | 不导入 controller、record 或搜索策略 |
| `plugins.targets` | frozen verl/MindSpeed adapter、serving runner、CPU toy | 封装启动脚本、Hydra 组合与实测采集；toy 为合成数据 |
| `plugins.hardware` | 通用硬件接口、Ascend 实现、拓扑/HBM/H2D/通信/放置 | 芯片能力以探测为准，不按型号猜带宽 |
| `plugins.workflows` | PBT、schedule、perf、kernel、DGM、历史对照与报告 | 保留各自既有编排/裁决，不冒充已接入通用 controller |
| `record` | 原子写入、冻结记录、源码指纹、ledger 和只读报告 | 仅依赖 core；历史专用报告迁至 workflow plugin |
| `cli` | 构造插件/策略/评估/目标，统一命令入口 | 唯一顶层组合位置 |

完整路径映射见 [migration-map.json](migration-map.json)。`rsi/*.py` 中旧入口是兼容层，实际实现位于上述包内；旧导入与新实现共享模块身份，保留原来的调用和测试替换语义。`rsi.sandbox` 从文件改为包，仍支持 `python -m rsi.sandbox`。

## 一轮物理 RSI

1. CLI 读取 context、候选空间、同任务 history 和显式预算，构造 frozen verl target、PhysicsPolicy、测量检查与 PerformanceGoal。
2. controller 调用 target 准备：验证真实模型结构、最终基线配置及允许搜索的执行参数；冻结源码、launcher、context、候选集和预算。
3. 先写执行意图再测独立基线。意图存在而结果缺失时，恢复会要求核对进程和费用，禁止自动重跑。
4. `analyze/knowledge/search` 根据物理模型和已完成反馈提出候选。`agent.harvest` 核对被选配置；预测在执行前写入 `proposal-NNN.json`。
5. target 获取协作设备锁，组合 Hydra 配置并审计冻结字段，核对最终配置与建模输入一致后执行。结果由训练指标和外部 HBM sampler 获取。
6. evaluate 检查成功状态、完整有限数值、正工作量、显存容量、token 相对原始基线 ±5%、reward 相对原始基线下降不超过 0.03。
7. adopt 将通过检查的吞吐与**上一个已采纳父配置**比较：

   `ln(candidate_throughput / parent_throughput) > ln(1 + min_gain)`。

   默认 `min_gain=0.03`。达到门槛才更新已采纳父配置。搜索可以从其他可行实测点学习，不等于它们已被采纳。
8. 原始结果连同原预测反馈给 knowledge/search。所有尝试，包括 OOM、错误和组合配置失败，都计入预算。逐轮重算裁决并保存 report。

**此采纳是探索期临时结论，不是发布证据。** 物理 campaign 尚未实现参考项目的分段 L4、paired confidence lower bound、real-length recheck、独立 holdout clean confirmation 和交付复测，因此 `released` 始终为 false。原 `perf` 专项流程已有的配对确认仍走自己的协议，不能据此宣称物理 controller 已拥有同样能力。

## 记录、恢复和停止

```text
run/
  protocol.json                 # context、预算、space、历史输入、源码/target seal
  intents/{baseline,trial-*}.json # 执行前意图；中断后防止重复启动
  reference.json                # 当前 campaign 基线实测
  baseline-receipt.json          # 基线指纹
  proposal-001.json              # 执行前预测与排名
  trial-001/observation.json     # target 实测 + 原预测 + proposal 指纹
  turns/0001/verdict.json        # 原始观测指纹、检查与采纳结果
  TASK.md                       # 最新任务简报：实测与建议分开
  history.json                  # 可反馈的已完成结果
  ledger.json / report.md        # 只从已完成记录生成
  complete.json                 # 停止原因、费用、完整性；不代表 release
```

恢复只重放同一版本、同一协议下的已完成实验，并重算候选顺序和裁决；不会再次启动它们。若配置、预算、源码、候选、预测或既有结果指纹不一致则拒绝。wall time 以执行实际耗时与 adapter 报告费用的较大者计入，包括清理；建模、哈希和报告的 controller 开销不在执行预算内。

`stop` 在当前实验结束并记账后停止；不直接杀正在测量的进程。清除 stop 请求后才能继续。输出目录锁避免同一 run 并发恢复；设备租约避免遵守同一 `RSI_LEASE_ROOT` 的本机 RSI 进程同时占用相同设备。它**不能阻止外部作业，也不是跨容器或跨机资源调度器**；多容器需要共享租约目录且设备 ID 口径一致。

## 使用

无需安装即可使用 `python -m rsi`。如需 `rsi` 命令，可在已有环境中用 `uv pip install -e '.[config]'` 安装；此包不安装或替换远端的 torch/verl/MindSpeed 栈。

```bash
python -m rsi --help
python -m rsi plugins
python -m rsi doctor --stage /path/to/frozen-stage
python -m rsi validate --context examples/physics-qwen35.json

# CPU 合成集成示例，不需要 NPU，不代表性能结果。
python -m rsi toy --output /tmp/rsi-architecture-demo
python -m rsi toy --output /tmp/rsi-architecture-demo  # 恢复，不重测
python -m rsi report --run /tmp/rsi-architecture-demo

# 离线规划，复用现有物理模型和历史记录。
python -m rsi physics plan \
  --context examples/physics-qwen35.json \
  --baseline reports/high-order-evidence/reference.json \
  --output /tmp/physics-proposal.json

# 以下是需要另计真实训练预算的示例，本次重构未执行。
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
python -m rsi optimize \
  --stage /path/to/frozen-stage \
  --context examples/physics-qwen35.json \
  --output /path/to/frozen-stage/architecture-campaign \
  --trials 6 --timeout 1500 --total-seconds 10800 --min-gain 0.03

python -m rsi stop --run /path/to/frozen-stage/architecture-campaign
python -m rsi clear-stop --run /path/to/frozen-stage/architecture-campaign
# 将 optimize 换成 resume，保留上面所有参数恢复。

# 专项流程可由新入口调用，原参数和旧模块命令保持有效。
python -m rsi population --help
python -m rsi perf --help
python -m rsi schedule --help
```

冻结 Qwen target 仍针对既有 **16 卡 Qwen3.5/geo3k stage**，不是任意模型训练 launcher。通用物理模型可以离线分析其他受支持结构；换真实训练目标应实现新 Target，不能只修改 context 绕过 stage 审计。

## 迁移与验收边界

- 旧实验 JSON/CSV、README 实验数值和失败结果保持原样。历史 replay 不启动训练，也不伪造新结果。
- 旧 CLI 和 Python 导入兼容；旧 campaign 的源码指纹与新版不同，**不允许在新版中原地继续旧 campaign**。需要原版源码恢复旧运行，或新目录和新预算；历史实测可经同 context history 显式作为 warm start 导入。
- 代码组织已整体迁移，物理建模 RSI 已接入统一循环。PBT 的多成员 checkpoint/并行生命周期和 perf 的配对确认属于专项 workflow，没有硬套单候选循环。
- 只有单账号完整性检测；没有实现参考项目 root / rsi-coder / rsi-gate 三主体隔离、外部可信采集器封存和受信任发布。源码/记录 hash 不能防止同账号攻击者同时改证据与 seal。
- 没有外部 coding-agent backend、rsi-ctl 服务或自动训练源码重写。本次 `agent` 是提案边界，与禁止子 agent 的执行要求一致。
- `tests/test_architecture.py` 检查包依赖、进程入口、训练框架导入边界，并覆盖预算、停止/恢复、中断防重跑、原始结果篡改检测、错误预测不能采纳、相对父配置裁决及源码变化拒绝。

重构本身不改变物理公式或历史策略评分，也不构成新的吞吐提升证据。历史上随机搜索仍优于那次高阶 RSI；新控制层不能把该结论改写成成功。

## 本次验证（2026-12-10）

| 验证项 | 结果 | 口径 |
|---|---|---|
| Windows 本地回归 | 95 项通过 | Python 3.10；不含依赖本机未安装 PyTorch 的两个测试模块 |
| 远端已有容器完整回归 | 97 项通过 | Python 3.12；先 source CANN/ATB；独立源码目录，未改动原训练 stage |
| 新架构测试 | 15 项通过 | 包含在上述测试数内；状态机、费用、恢复、审计和依赖边界 |
| 两组历史物理回放 | 两份完整 `replay.json` 均与重构前相等 | 使用归档原始日志；没有把缺失日志当作新 OOM 诊断 |
| CPU toy 与重复恢复 | 通过 | 合成吞吐；不能作为真机性能数据 |
| 新/旧命令帮助、离线 plan、diff 检查 | 通过 | 旧入口保留，README 和架构文档无个人工号 |

完整测试命令为 `python -m unittest discover -s tests`。本次没有新训练候选、设备性能探针或随机搜索对照。
