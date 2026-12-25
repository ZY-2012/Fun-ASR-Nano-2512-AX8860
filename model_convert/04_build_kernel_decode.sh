#!/usr/bin/env bash
# Step 4: Build Qwen3-0.6B 28-layer 1D-RoPE MXFP8 decode group + fused lm_head (c4096, 4 cores).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

CDIR="$FUNASR_AXDSL/models/fun_asr_nano/decode"
NAME="fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4"
mkdir -p "$FUNASR_KDIR"

start=$(date +%s)
MODEL="$FUNASR_ORIG/Qwen3-0.6B" \
PYTHONPATH="$NPU_791/axnn:$NPU_791/sgl-kernel-axera/python:$CDIR:${PYTHONPATH:-}" \
nice -n 10 "$PYTHON_BIN" -u "$CDIR/build_decode.py" "$FUNASR_KDIR" --layers 28 --name "$NAME" \
  > "$FUNASR_BUILD/build_${NAME}.log" 2>&1

echo "decode built in $(( $(date +%s) - start ))s -> $FUNASR_KDIR/${NAME}.axmodel"
md5sum "$FUNASR_KDIR/${NAME}.axmodel" "$FUNASR_KDIR/${NAME}.layout"
