#!/bin/bash
# 950 hardware microprobe: single-card GEMM/H2D/D2H/HBM + 8-card HCCL all_reduce.
set -x
cd "${RSI_ROOT:-/mnt/share/w00889319/verl-rsi-wc}"

ASCEND_RT_VISIBLE_DEVICES=0 bash scripts/run.sh -m rsi.plugins.hardware.probe \
  --device npu:0 \
  --shape 144,512,2048 \
  --shape 1152,2048,2048 \
  --shape 2048,768,2048 \
  --shape 4096,2048,2048 \
  --size-mib 256 --repeats 10 \
  --output /data/verl-rsi/probe-950.json

echo "=== GEMM/H2D probe done ==="
cat /data/verl-rsi/probe-950.json

ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash scripts/run.sh \
  -m torch.distributed.run --standalone --nproc-per-node=8 \
  -m rsi.bandwidth --sizes-mib 4 32 128 2>&1 | tail -30

cp /data/verl-rsi/probe-950.json /mnt/share/w00889319/probe-950.json
echo "=== ALL DONE ==="
