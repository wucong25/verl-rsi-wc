#!/bin/bash
# 8-rank HCCL all_reduce probe with loopback rendezvous (hostname unresolvable in container).
set -x
cd "${RSI_ROOT:-/mnt/share/w00889319/verl-rsi-wc}"
ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 timeout 280 bash scripts/run.sh \
  -m torch.distributed.run --rdzv-backend c10d --rdzv-endpoint 127.0.0.1:29511 \
  --nnodes 1 --nproc-per-node 8 \
  -m rsi.bandwidth --sizes-mib 4 32 128 > /data/verl-rsi/hccl-probe.log 2>&1
echo "exit=$?"
grep -o '{.*}' /data/verl-rsi/hccl-probe.log | tail -20
cp /data/verl-rsi/hccl-probe.log /mnt/share/w00889319/hccl-probe.log
echo "=== HCCL DONE ==="
