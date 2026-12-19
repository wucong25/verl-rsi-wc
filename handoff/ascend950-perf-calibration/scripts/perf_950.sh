#!/bin/bash
# 950 end-to-end: smoke train -> perf train search. Run inside wjz_a5_rsi.
set -eo pipefail
cd "${RSI_ROOT:-/mnt/share/w00889319/verl-rsi-wc}"

echo "=== NPU occupancy check ==="
busy=$(npu-smi info | sed -n '/Process id/,$p' | grep -cE '^\| [0-9]+ +\| [0-9]+' || true)
if [ "$busy" != "0" ]; then
  echo "NPU BUSY ($busy processes); aborting per policy"
  exit 3
fi

echo "=== smoke: rsi.launch 2 steps on devices 0-7 ==="
bash scripts/run.sh -m rsi.launch \
  --data /data/verl-rsi/datasets \
  --output /data/verl-rsi/smoke-950 \
  --devices 0,1,2,3,4,5,6,7 --steps 2 --response 64 --cpu-adam \
  'actor_rollout_ref.actor.checkpoint.save_contents=[model]' 2>&1 | tail -20

echo "=== perf train search (generations 2, width 2) ==="
bash scripts/run.sh -m rsi.perf train --data /data/verl-rsi/datasets \
  --output /data/verl-rsi/perf-950 \
  --devices 0,1,2,3,4,5,6,7 \
  --generations 2 --width 2 --steps 4 --response 64 --val-samples 32 \
  --memory-objective hbm --hbm-interval 2 2>&1 | tail -30

echo "=== ALL DONE ==="
