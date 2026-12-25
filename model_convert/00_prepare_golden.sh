#!/usr/bin/env bash
# Step 0: Generate Host PyTorch FP32 reference outputs (used for audio.enc accuracy checks).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$FUNASR_ART/host_golden"
ARGS=(--model-dir "$FUNASR_ORIG" --out-dir "$FUNASR_ART/host_golden")
if [[ -n "${FUNASR_REPO:-}" ]]; then
    ARGS+=(--funasr-repo "$FUNASR_REPO")
fi
"$PYTHON_BIN" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/make_host_golden.py" "${ARGS[@]}"
