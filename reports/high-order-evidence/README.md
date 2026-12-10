# v3 真机对照证据

2026-12-10，seed `20261210`，16 NPU，Qwen3.5-35B-A3B / geo3k；新基线 + 随机组 6 次 + 高阶组 6 次，共 13 次运行。源码、启动器和搜索实现指纹均未变化，独立原始指标核验通过。

- [结果大表](../high-order-live.md) / [CSV](../high-order-trials.csv)
- `report.json`：汇总、每次观测、预测误差、累计算力曲线。
- `protocol.json`：冻结的空间、预算、上下文和指纹。
- `random/`、`high_order/`：运行前预测与运行后观测，含 36 组模型留一误差。
- `independent-verification.json`：四步原始指标、配置、显存、阶段耗时和成本核验。
- `raw-evidence.tar.gz`：完整原始运行目录，包含日志、逐步指标、resolved YAML、显存摘要、探针与拓扑。

证据包 SHA256：

```text
d18dd69431f759cbbeb2a7223b942bfc512a3bbe1c906991cf4cfbbddb4acfd1
```

复核时先解压原始包，保持预测文件原始字节；Git 在 Windows 检出时可能转换纯文本文件的换行，影响 SHA256。

```bash
mkdir -p /tmp/rsi-high-order-evidence
tar -xzf reports/high-order-evidence/raw-evidence.tar.gz -C /tmp/rsi-high-order-evidence
# 在原训练环境或已提供 PyYAML 的环境中执行；不启动训练。
python reports/verify_high_order_metrics.py /tmp/rsi-high-order-evidence
python reports/render_high_order.py /tmp/rsi-high-order-evidence/report.json \
  --evidence /tmp/rsi-high-order-evidence --output /tmp/high-order-live.md \
  --csv /tmp/high-order-trials.csv
```

搜索策略重放需运行 `rsi.high_order_benchmark.report(Path(...))`，它重新生成每轮候选和预测并核对封存哈希。原始记录不可因事后分析修改；后续算法修订应使用新的版本和新实验目录。

本轮随机搜索更好；单 seed、四步测量不构成统计显著或长期收敛结论。所有 5 次 OOM 均未被自动分类器确认阶段，因此只更新软风险，未建立阶段硬边界。
