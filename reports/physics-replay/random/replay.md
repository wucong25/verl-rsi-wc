# 物理模型历史回放

historical fixed-order prequential diagnostic, NOT a new search-policy experiment

历史组：random；成功样本：4。

| 候选 | 状态 | 预测 step 秒 | 实测 step 秒 | 预测峰值 GiB | 实测峰值 GiB | OOM 阶段 |
|---|---|---:|---:|---:|---:|---|
| trial-001 | ok | 176.41 | 158.62 | 53.05 | 53.14 | — |
| trial-002 | oom | 142.71 | — | 47.10 | 63.98 | update_actor |
| trial-003 | ok | 161.94 | 155.29 | 45.79 | 57.16 | — |
| trial-004 | ok | 132.19 | 143.72 | 45.83 | 56.76 | — |
| trial-005 | oom | 161.92 | — | 64.09 | 63.98 | unknown |
| trial-006 | ok | 144.78 | 152.05 | 58.60 | 53.09 | — |

误差（只统计成功候选）：

```json
{
  "success_count": 4,
  "step_mape": 0.07073647713392592,
  "peak_mae_gib": 6.974752825684844,
  "constant_baseline_step_mape": 0.030539744365832094
}
```

OOM 峰值是受容量限制的观测，不是真实需求。阶段分类是新解析器的诊断结果，原始历史记录未修改。

此表不能证明新策略优于随机搜索；新推荐未运行，不能复用其他候选的结果替代。
