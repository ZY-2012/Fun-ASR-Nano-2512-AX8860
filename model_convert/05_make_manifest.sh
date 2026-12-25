#!/usr/bin/env bash
# Step 5: Generate manifest.json and kernels.md5 with 40 shared-bank contract assertions.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

cd "$FUNASR_AXDSL/models/fun_asr_nano"
FUNASR_KDIR="$FUNASR_KDIR" "$PYTHON_BIN" make_manifest.py
cat "$FUNASR_KDIR/kernels.md5"
