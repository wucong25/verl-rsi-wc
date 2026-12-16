# RL 事件仿真与进化证据

[P0 审计与真机证据](source-aware-p0.md)记录了搜索空间退化和 Actor 微批排序翻转。这里加入性能仿真、经验迁移接口及代码候选审查。

| 阶段 | 可执行实现 | 证据范围 |
|---|---|---|
| P1 | 事件图调度器处理依赖、独占资源、跨阶段 buffer 生命周期、关键路径和相邻更新周期 | 资源与通信重叠由计划显式指定。真实时长可取来自训练日志的阶段时间。现有共卡样例覆盖观测到的四段，完整异步调度、权重同步耗时和训练语义仍需后端证明 |
| P2 | 读取封存真机记录并核验基线、提案、预测和逐轮观测指纹。根据任务、模型、硬件、执行环境及 workload 隔离经验 | 同模型、硬件和执行环境但任务不同的记录作为优化假设返回。前瞻排序门槛和显存准入继续基于当前任务证据 |
| P3 | 复用已有 DGM CPU 隔离资格检查。将 CPU oracle 的候选字节指纹与真实训练封存的源码树指纹绑定 | 输出审查材料。候选采纳需要配对复测、梯度与 log-prob、KL、质量和收敛证据，以及人工审查 |

```bash
python -m rsi event-graph --plan examples/event-graph-stages.json \
  --observation "$RUN/trial-001/observation.json" --output timeline.json

python -m rsi experience --run "$RUN" --output experience.json
python -m rsi experience --archive experience.json --protocol "$RUN/protocol.json" \
  --output retrieved.json

python -m rsi code-review --oracle "$ORACLE/report.json" --tree "$BACKEND_SOURCE_TREE" \
  --candidate pipeline.py --run "$CANDIDATE_RUN" --output code-review.json
```

事件计划使用 schema 1。每条事件声明 ID、阶段、来源、依赖、资源及固定耗时或观测字段。用不同资源名表示可以重叠的执行通道。需要共享一个独占资源的事件声明相同资源名。可选的 `memory_domains` 使用字节计量容量及驻留内存，`buffers` 从其 `start` 事件开始，到 `release` 事件完成后释放。内存峰值是对声明计划的计算，物理显存采样及安全裁决仍由训练控制器负责。

经验库以报告为独立输出。运行目录保留原始文件。查找跨任务经验时需要完整模型、硬件和软件指纹匹配，不能据此扩展真机安全边界。因性能评估或约束不合格被拒绝的样本仍保留执行状态与成本。只有可从前缀重建的预测才记录前瞻残差。

代码审查要求同一候选文件先通过 CPU oracle，再出现在训练封存的源码树。如果只提供 CPU 证据，审查保持 `cpu_qualified`。提供训练目录时会逐个核验来源。当前已有 PPO CPU oracle 适用于其明确的流水线候选接口，MindSpeed 或 vLLM 补丁需自己的数值与性能资格检查。
