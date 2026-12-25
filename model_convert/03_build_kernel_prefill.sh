#!/usr/bin/env bash
# Step 3: Build Qwen3-0.6B 28-layer 1D-RoPE MXFP8 prefill256 kernel (c4096, 4 cores).
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_make_clean_sgl.sh"

CDIR="$FUNASR_AXDSL/models/fun_asr_nano/text"
BDIR="$FUNASR_AXDSL/models/fun_asr_nano/decode"
OUT="$FUNASR_BUILD/prefill_out"
NAME="fun_asr_nano_prefill256_mx8_c4096_npu4"
rm -rf "$OUT"
mkdir -p "$OUT" "$FUNASR_KDIR"

export RUN_MODE=CRUN
export PYTHONPATH="$NPU_CAD/axnn:$CLEAN_SGL:$CDIR:${PYTHONPATH:-}"
marker="$OUT/.compile_start"
touch "$marker"
start=$(date +%s)

nice -n 10 "$PYTHON_BIN" -u "$CDIR/build_prefill.py" "$OUT" \
  --config "$FUNASR_ORIG/Qwen3-0.6B/config.json" --layers 28 \
  > "$FUNASR_BUILD/build_${NAME}.log" 2>&1 &
pid=$!
found=""
last_sz=0
stable=0
while kill -0 "$pid" 2>/dev/null; do
  hit=$(find "$OUT" -name '*.compiled.axmodel' -newer "$marker" 2>/dev/null | head -n 1 || true)
  if [[ -n "$hit" ]]; then
    sz=$(wc -c < "$hit" | tr -d ' ' || echo 0)
    if [[ "$sz" -gt 0 && "$sz" == "$last_sz" ]]; then
      stable=$((stable + 1))
      if [[ "$stable" -ge 2 ]]; then
        found="$hit"
        kill -TERM "$pid" 2>/dev/null || true
        break
      fi
    else
      last_sz=$sz
      stable=0
    fi
  fi
  sleep 2
done
wait "$pid" 2>/dev/null || true
if [[ -z "$found" ]]; then
  found=$(find "$OUT" -name '*.compiled.axmodel' -newer "$marker" 2>/dev/null | head -n 1 || true)
fi
if [[ -z "$found" ]]; then
  echo "FAILED: no compiled prefill axmodel" >&2
  tail -n 40 "$FUNASR_BUILD/build_${NAME}.log" >&2
  exit 1
fi
dst="$FUNASR_KDIR/${NAME}.axmodel"
cp "$found" "$dst"
"$PYTHON_BIN" "$BDIR/board_io.py" "$dst"
echo "prefill built in $(( $(date +%s) - start ))s -> $dst ($(wc -c < "$dst" | tr -d ' ') bytes)"
md5sum "$dst"
