#!/usr/bin/env bash
# Step 2: Build Fun-ASR-Nano-2512 4-core BF16 audio encoder + adaptor NPU kernel.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_make_clean_sgl.sh"

CDIR="$FUNASR_AXDSL/models/fun_asr_nano/encoder"
NAME="fun_asr_nano_audio_enc_bf16_npu4"
mkdir -p "$FUNASR_KDIR" "$FUNASR_BUILD/audio_cache"

cd "$CDIR"
PYTHONPATH="$NPU_CAD/axnn:$CLEAN_SGL:$CDIR:${PYTHONPATH:-}" \
"$PYTHON_BIN" -u build_audio.py \
  --out "$FUNASR_KDIR" \
  --cache "$FUNASR_BUILD/audio_cache" \
  --name "$NAME"

md5sum "$FUNASR_KDIR/${NAME}.axmodel"
