# 热启动实验：反馈起效，但搜索收益没有改善

本轮训练源码固定为 `cefb88f`，seed 为 `20261210`，导入上一轮物理模型的 6 条反馈。预算是最多 6 次候选、10,800 秒训练执行成本，失败计入预算。实际执行基线与 2 次候选后由策略主动停止，耗时 2,636.20 秒；没有追加训练，也没有为凑满次数放宽显存门槛。

## 结果意味着什么

本轮唯一成功候选吞吐为 **134.060 tokens/s/NPU**，相对新基线 **133.580** 提升 **0.359%**，未达到 3% 临时采纳阈值。历史随机搜索 6 次最佳提升为 **7.03%**；本轮只有 2 次，不能包装成完整的 6 对 6 对照。

在共同的 43.94 分钟训练执行成本内，本轮先得到 0.36% 的小幅收益，历史两组在该时间点尚未得到正收益。但这既不代表最终收益更高，也不证明模型排序更好：本轮提前停止、只有一个成功样本，且额外使用了历史反馈。取得历史反馈的成本另列，不能忽略冷热启动差异。

## 反馈怎样改变下一步

| 决策时点 | 步时预测器 | 峰值显存预测器 | 可选安全候选数 | 选择路径 |
|---|---|---|---:|---|
| 第 1 次运行前 | constant | constant | 14 | prediction_failed_coverage |
| 获得第 1 次反馈后 | constant | local | 1 | prediction_failed_coverage |
| 第 2 次异常退出后 | constant | local | 0 | needs_memory_measurement_or_smaller_candidates |

第 1 次运行的配置为：关闭 actor 参数卸载、KV 预算 0.4、block 重计算 12 层、rollout TP=4。显存峰值预测 **51.691 GiB**，实测 **57.298 GiB**，低估 **5.606 GiB**；预测上界 **54.921 GiB** 也低于实测 **2.377 GiB**。这直接说明当前启发式显存上界不具有覆盖保证。

新反馈加入后，峰值模型由常数预测切换为局部残差校正，同时使用当前预测器的单侧低估误差计算余量。安全候选从 14 个缩为 1 个。第 2 次执行了最后一个候选，却发生 worker 异常；它被记为已尝试，此后剩余 15 个候选的最小预测上界为 **65.076 GiB**，高于 **64−2=62 GiB** 的安全阈值。

第 2 次失败没有被当作显存成功样本或设备 OOM：对共同剩余候选逐项比较，失败前后的步时、峰值和上界数值均未改变。停止是因为最后一个估计安全的候选已经尝试，而非把失败时的 **16.073 GiB** 错当作完整训练峰值学习。

步时预测一直由常数控制胜出，因此两次选择都走覆盖探索。唯一成功样本的步时 MAPE 为 **0.277%**，与直接使用新基线步时完全相同，不能据此宣称性能模型有增量预测能力。

## 失败与核验

第 2 次在 `actor_rollout_wg.init_model()` 阶段发生 `ray.exceptions.ActorDiedError`，退出码 1，用时 269.15 秒。Ray 的错误文字列出了 OOM killer、进程终止和崩溃等可能原因，但没有证实其中任何一种；当前没有可归因的 worker 专属日志，因此保留 `error`，不改标为设备 OOM。

初版自动后处理只接受完整 6 次，因而拒绝了这次提前停止。修正后的核验显式启用 `--allow-policy-stop`，检查原始指标、配置审计、源码指纹、历史反馈、两次决策重放和最终停止决策；**3 个执行记录核验通过，campaign_complete 仍为 false**。没有修改原始训练记录。

## 后续优化方向

- 先采集参数加载、rollout 和 actor update 各阶段显存及异常归因；聚合峰值不足以辨别哪个阶段限制搜索。
- 检验显存预测器切换对安全候选集合的影响，并以单侧低估误差作为独立验证指标。当前小样本选择和全局余量组合会迅速压缩搜索空间。
- 为无安全候选的情况设计明确的测量分支或更小配置搜索空间，单独记录协议与预算；不能直接降低安全余量并继续冒充原协议实验。
- 保留常数控制和覆盖探索。只有步时模型在新的前瞻样本上胜过常数控制，才恢复对模型排序收益的主张。

这些是本轮证据支持的后续方向，尚未作为新策略运行。原预算最多可再容纳 4 次候选，但剩余预算不是绕过显存门槛或改变对照协议的理由。

## 复核材料

- [逐轮数据与对照表](README.md)、[机器可读结果](comparison.json)、[逐轮 CSV](trials.csv)。
- [独立重放核验](partial-verification.json)、[原始证据归档](raw-evidence.tar.gz)、[归档 SHA-256](raw-evidence.tar.gz.sha256)。
- 归档保留最初后处理拒绝结果；独立重放核验文件是后来对提前停止状态进行的补充验证。

训练结束后，在原封存源码环境进行核验；允许提前停止不会把它标记为完成全部预算：

```bash
python /path/to/reporting/scripts/verify_physics_run.py \
  --source /path/to/sealed-source --stage /path/to/stage \
  --run /path/to/warm-run --history /path/to/initial-history.json \
  --allow-policy-stop --output /tmp/partial-verification.json

python -m scripts.compare_warm_search \
  --warm /path/to/warm-run --physics /path/to/cold-physics-run \
  --random /path/to/historical-random-run --history /path/to/initial-history.json \
  --verification /tmp/partial-verification.json \
  --physics-startup-failure /path/to/old-startup-failure/reference.json \
  --output /tmp/warm-comparison
```
