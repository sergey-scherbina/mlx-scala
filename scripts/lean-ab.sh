#!/bin/bash
# The router leant on the hot cache, measured: qwen4Lean (hit rate, agreement, log-prob, KL, tok/s per alpha).
# Refuses on a busy machine (swap above SWAP_MAX_GB, default 2; another okay-mlx / weft busy above 30% CPU): a number
# taken under load is not a number. Log: ~/work/my/okay-desk-private/qwen4/lean-<time>.log
set -eu
max=${SWAP_MAX_GB:-2}
used=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
if [ "$(echo "$used / 1024 > $max" | bc -l)" = 1 ]; then echo "swap used ${used} MB > ${max} GB: not now"; exit 1; fi
busy=$(ps -Ao pcpu,command | awk '/okay-mlx serve|okay-weft-run|MLX_SCALA|qwen4/ && !/awk/ && $1 > 30 {print}' | head -1)
if [ -n "$busy" ]; then echo "busy: $busy"; exit 1; fi
log=~/work/my/okay-desk-private/qwen4/lean-$(date +%Y%m%d-%H%M%S).log
cd "$(dirname "$0")/.."
echo "log $log"
sbt -batch "llmJVM/Test/runMain mlx.llm.qwen4Lean ${HELD:-12} ${TOKENS:-100} ${SLOTS:-32}" 2>&1 | tee "$log"
