# 真机反馈驱动的性能与显存模型自进化

已将反馈更新接入 `PhysicsPolicy`：每轮使用已完成实验重新校准耗时、阶段耗时与显存模型，验证不同校准方式，再决定下一轮使用哪个预测器。另提供 `python -m rsi evolve`，把已完成的 campaign 导入为可复用的历史、模型状态和下一轮建议，全程不启动训练。

这是**校准模型与模型选择的自进化**，候选模型族仍由代码定义；不是自动发现任意物理公式或自动修改训练源码。实测不足时继续覆盖探索，不能把一次拟合当作性能提升证明。

## 更新规则

每个目标独立维护四个预测器：`global`（全局残差）、`local`（物理特征相似度加权残差）、`regime`（相同驻留/并行布局的残差）和 `constant`（历史实测中位数对照）。目标包括整体 step、各关键阶段耗时、峰值 HBM，以及存在实际分阶段采样时的阶段 HBM。

- 耗时：`预测 = 物理估计 × exp(median(log(实测 / 物理估计)))`。
- 显存：`预测 = max(0.001, 物理估计 + median(实测 − 物理估计))`。
- `local` 沿用物理相似度与全局先验收缩；`regime` 按参数卸载、优化器卸载、actor TP/PP/EP、rollout TP 分组，没有组内样本则退回全局。KV、重计算等仍通过底层物理公式影响预测，不为每种配置建立独立记忆表。
- 每轮先生成所有预测器的影子预测，再读取该轮结果。耗时误差使用绝对对数误差，显存使用绝对 GiB 误差。至少 3 个前缀外验证样本，且平均误差比全局模型降低超过 10%，才采用误差最小的挑战者；否则使用全局模型。每轮重新判定，后续失败可使模型退回全局或切换。
- 整体 step 预测还必须优于中位数常数对照，才能继续信任收益排序。常数预测器胜出时，各配置不能凭它获得虚构的预测收益，搜索转为覆盖探索。
- 已有质量门槛未通过的成功运行，不用于性能/显存回归。任务指纹必须完全一致，不直接迁移到另一模型、硬件或工作负载。

显存上界采用当前显存预测器的**单侧低估残差**，至少有两个同驻留/布局验证样本才使用组内误差，否则使用全局误差，并保留配置的最小不确定度。设备 OOM 的采样峰值仅作为被容量截断的下界：不参与成功显存回归，不产生速度标签；同配置被标记不可行，同组邻近配置扩展不确定度。阶段未知就保持未知，不能从一个全局峰值推断 actor 或 rollout 的分阶段占用。该上界仍是启发式，不是无 OOM 保证。

## 使用已有实验

先将 [真机证据归档](../physics-live/raw-evidence.tar.gz) 解压到独立目录：

```bash
mkdir -p /tmp/physics-evidence
tar -xzf reports/physics-live/raw-evidence.tar.gz -C /tmp/physics-evidence
python -m rsi evolve \
  --run /tmp/physics-evidence/physics \
  --output /tmp/physics-evolved

# 读取更新后的历史，重新计算建议；不启动训练。
python -m rsi physics plan \
  --context /tmp/physics-evolved/context.json \
  --baseline /tmp/physics-evolved/baseline.json \
  --space /tmp/physics-evolved/space.json \
  --history /tmp/physics-evolved/history.json \
  --output /tmp/physics-evolved/replanned.json
```

输出 `evolution.json` 保存模型版本、由上下文与实测数据计算的 revision、各目标误差、逐轮切换、原始文件 SHA256 与诊断；`history.json` 保存可继续学习的观测；`next-proposal.json` 保存候选排序、可行性、优化方向及完整模型状态。输入目录禁止作为输出目录，源实验文件不修改。

导入会检查完成/完整性标记、观测数量、上下文及 history 与逐轮 observation 的一致性；这不是对原始训练日志的重新核验，也不是防篡改信任边界。原始 7 次运行的独立核验见 [真机报告](../physics-live/README.md)。

新 campaign 的 `python -m rsi optimize` 已默认使用更新逻辑，可用 `--history /tmp/physics-evolved/history.json` 导入经验，仍需显式提供 stage、context、output 与训练预算。必须创建新 campaign；源码指纹已变化，不能续跑旧的封存实验。导入经验的实验属于热启动，不能再作为冷启动对照。

每轮提案保存模型 revision 与影子预测，实测写入 history，下一轮自动更新。历史重建的预测标记为 `retrospective_prefix_replay`，验证中不计作真正运行前记录的预测；更新后的全局误差和前瞻样本数分别可见。

## 对新版 6 轮真机数据的回放

固定原始候选顺序，仅使用每轮之前的反馈，不补跑训练，也不替换任何候选结果。实现是在看到实验结果后开发的，因此仍是**事后回放，不是盲测或新的搜索性能实证**。

| 指标，5 个成功候选 | 旧残差模型 | 自进化模型 |
|---|---:|---:|
| step MAPE | 5.68% | 5.03% |
| 峰值 HBM MAE | 6.08 GiB | 6.55 GiB |
| 固定本轮基线 step 的 MAPE | 2.52% | 2.52%（共同对照） |

**耗时误差略降，显存误差反而增加，且耗时仍不如固定基线。** 第 5、6 轮的 step 与峰值预测转为常数对照；不能拿最终挑出的预测器在历史上的低误差冒充整个在线选择过程的误差。第一轮 OOM 仍无法被过去不存在的反馈预见。

最终状态保留 `ranking_trusted=false`，下一轮仍走 `prediction_failed_coverage`。阶段模型对 `gen` 和 `old_log_prob` 使用常数，对 `ref` 和 `update_actor` 保留全局物理残差。诊断优先建议补采 rollout 阶段、分阶段 allocated/reserved HBM 和 OOM 位置；聚合耗时不足以单独识别 GEMM 效率、通信带宽或 H2D 系数，因此不会擅自改写硬件参数。

完整逐轮预测、误差、切换、模型状态与证据指纹见 [evolution.json](evolution.json)。新建议尚未真机执行，未证明搜索收益或显存可行性优于旧策略。

## 验证

```bash
python -m unittest discover -s tests -p test_model_evolution.py
python -m unittest discover -s tests
```

专门测试覆盖前缀隔离、确定性恢复、记录与回放来源区分、常数对照门控、OOM 截断与同配置阻断、卸载分组隔离、质量失败排除、非法输入、导入一致性和证据目录保护。没有新增真机训练预算或训练任务。

8 项新增测试通过；隔离的 Ascend 容器副本中全量 **109 项测试通过**，使用 CPU 测试，不启动 NPU 训练。本地全量发现过程中两个旧模块因缺少 PyTorch 无法导入，已由上述容器回归覆盖。导出的 history 再经 `physics plan` 计算，与回放输出的下一轮提案完全一致。
