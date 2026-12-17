# Ascend 950 端到端训练性能寻优与建模校准 — 交接文档

日期：2026-12-16/17。执行环境：8×Ascend 950DT(144 GiB HBM/卡）训练服务器（主机名 rack16os2,openEuler aarch64)，容器内操作。

## 这次做了什么

1. **硬件抽象层**(已合入仓库代码):`rsi/plugins/hardware/chips.py` 新增 910B/910C/950 芯片档案（链路代价表按代区分，950 含 UB;compute/HBM 速率只放目录先验并强制 provenance，实测优先）;`ascend.py`/`base.py`/`placement.py` 接入 chip_family;`perf.py` 在 `--memory-objective hbm` 且未显式给 `--hbm-cap-gib` 时按实测容量 ×0.85 自动推导（记录在 selection.json);`runtime/policy.py` 兼容新版 verl 的 `masked_mean` 路径；新增 `tests/test_chips.py`。全部 21 个测试文件在容器内跑绿。
2. **端到端寻优**:`rsi.perf train` 在 950 上跑 Qwen3-30B-A3B GRPO(GSM8K),baseline + 4 候选 × 2 reps。
3. **硬件微探针**:950DT 首批实测速率（GEMM/HBM/H2D/HCCL)，回填 physics context。
4. **建模校准**：原始物理模型 vs 实测的残差分析，FeedbackModel 留一法/单基线校准实验。

## 关键结论

- **950DT 实测**(probe-950.json / hccl-950.json):GEMM BF16 大形状 329 TFLOPS、微形状(144×512×2048)仅 11.6 TFLOPS;HBM 拷贝 2880 GB/s;H2D/D2H ≈100 GB/s;HCCL all_reduce 8 卡 16/75.5/110 GB/s @ 4/32/128 MiB。
- **寻优**:harness 计分口径下保留基线(tp4/pp1/ep8/rollout_tp4,8.93 tok/s/NPU)。但信噪比分析显示 ref/update_weights 相位存在环境干扰尖峰(最高 44s),g002-01 被冤；干净稳态步口径下 5 配置在 28.7-30.8 s/步内打平，唯一真信号是 rollout_tp=8 使 gen 稳定快 2s。微负载(16 序列 × 144 token)下配置差异(~7%)淹没在噪声里。
- **建模**：微负载下各相位固定开销主导,roofline 项失效(原始模型低估 62-79%;gen 实测≈预测 20 倍,weight_sync≈15 倍)。FeedbackModel 单基线校准后单改动候选误差 1-3%,留一法平均 9%,Spearman 0.70。

## 目录内容

- `scripts/perf_950.sh` — 烟测 + perf 寻优入口(含 NPU 占用保护)
- `scripts/who_npu.sh` — NPU 占用检查(用卡前必跑;有占用需授权后清理)
- `scripts/convert_gsm8k.py` — GSM8K parquet → verl 数据格式
- `scripts/run_probe.sh` / `run_hccl.sh` — 单卡 GEMM/HBM/H2D 探针 + 8 卡 HCCL 探针(后者用 loopback rendezvous,容器主机名不可解析时需先 `echo "127.0.0.1 $(hostname)" >> /etc/hosts`)
- `scripts/build_context.py` → `artifacts/physics-950.json` — 物理建模 context(模型段取自 safetensors 头,workload 段取自 metrics.jsonl)
- `scripts/parse_hccl.py` → `artifacts/hccl-950.json`;`scripts/update_context.py` → `artifacts/physics-950-measured.json`(探针实测回填)
- `scripts/calibrate.py` — FeedbackModel 校准实验(用法:`python3 calibrate.py [context.json]`,默认假设参数 context)
- `scripts/extract_all.py` / `summarize_perf.py` / `signal_noise.py` — 结果提取与信噪比分析
- `artifacts/perf950_full.json` — 寻优全部原始结果(5 配置 × 2 reps 逐步计时 + selection/pareto)

## 复现步骤(容器内)

```bash
# 0. 准备:本仓库 checkout 到含 chips.py 的提交;模型在 /mnt/weight/Qwen3-30B-A3B;
#    数据集按 convert_gsm8k.py 转换后放入 /data/verl-rsi/datasets/{train,validation,holdout}.parquet
# 1. NPU 占用检查(有占用则等待/授权后清理),宿主机 wall 广播占用卡数与时长
bash scripts/who_npu.sh
# 2. 烟测 + 寻优(约 1.5 小时,结果在 OUTPUT 目录)
bash scripts/perf_950.sh        # 路径按需修改
# 3. 硬件探针(约 5 分钟)
bash scripts/run_probe.sh && bash scripts/run_hccl.sh
# 4. 建模与校准(纯 CPU)
python3 scripts/build_context.py
python3 scripts/parse_hccl.py && python3 scripts/update_context.py
python3 scripts/calibrate.py artifacts/physics-950-measured.json
```

脚本中 `/mnt/share/w00889319`、`/data/verl-rsi` 为本次执行环境路径。所有脚本支持用环境变量覆盖路径,复现时无需改代码:`RSI_ROOT`(仓库根)、`MODEL`(模型目录)、`CTX`/`CTX_OUT`(physics context 输入/输出)、`PROBE`、`HCCL`/`HCCL_LOG`/`HCCL_OUT`、`PERF_FULL`(寻优结果汇总 json)。

## 已知限制

- HCCL 只实测了 all_reduce/8 卡三个尺寸;其他集合操作/组走 fallback(all_gather、reduce_scatter、all_to_all、send_recv 未测),physics 告警会显式标出。
- 寻优负载是微负载(吞吐对比用),结论不能外推生产负载;建议放大 batch/response 后复跑,并用 `--paired` 交错模式压环境干扰。
- perf harness 计分(median of steps 2-4 × 2 reps)对单步污染敏感,建议按相位剔离群步后再聚合。
- 950 的 `ChipProfile.compute_tflops_bf16/hbm_gb_s` 仍为空:目录值无可信来源,以探针实测为准(本目录 artifacts 即首批实测)。
