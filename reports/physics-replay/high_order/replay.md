# 物理模型历史回放

historical fixed-order prequential diagnostic, NOT a new search-policy experiment

历史组：high_order；成功样本：3。

| 候选 | 状态 | 预测 step 秒 | 实测 step 秒 | 预测峰值 GiB | 实测峰值 GiB | OOM 阶段 |
|---|---|---:|---:|---:|---:|---|
| trial-001 | oom | 166.89 | — | 47.06 | 63.97 | update_actor |
| trial-002 | oom | 169.09 | — | 58.54 | 63.97 | unknown |
| trial-003 | ok | 176.41 | 159.45 | 40.25 | 50.83 | — |
| trial-004 | ok | 139.82 | 149.76 | 51.03 | 56.38 | — |
| trial-005 | ok | 170.78 | 159.24 | 56.32 | 57.21 | — |
| trial-006 | oom | 145.33 | — | 63.66 | 63.98 | update_actor |

误差（只统计成功候选）：

```json
{
  "success_count": 3,
  "step_mape": 0.08174333576976807,
  "peak_mae_gib": 5.603180357813834,
  "constant_baseline_step_mape": 0.031035590690228394
}
```

OOM 峰值是受容量限制的观测，不是真实需求。阶段分类是新解析器的诊断结果，原始历史记录未修改。

此表不能证明新策略优于随机搜索；新推荐未运行，不能复用其他候选的结果替代。
