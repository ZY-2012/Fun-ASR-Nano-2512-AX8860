#!/usr/bin/env bash
# Step 1: Convert official Fun-ASR-Nano-2512 model.pt -> text BF16 GGUF + mmproj BF16 & Q8_0 GGUFs.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

mkdir -p "$FUNASR_ART" "$FUNASR_BUILD/hf_text"
export PYTHONPATH="$FUNASR_LLAMA/gguf-py:$FUNASR_LLAMA:${PYTHONPATH:-}"

OUT_TXT="$FUNASR_ART/fun-asr-nano-2512-bf16.gguf"
OUT_MMP_BF16="$FUNASR_ART/mmproj-fun-asr-nano-2512-bf16.gguf"
OUT_MMP_Q8="$FUNASR_ART/mmproj-fun-asr-nano-2512-q8_0.gguf"

"$PYTHON_BIN" "$FUNASR_LLAMA/tools/axera/convert_fun_asr_nano_to_gguf.py" "$FUNASR_ORIG" \
  --mode text --outtype bf16 --model-name "Fun-ASR-Nano-2512" \
  --tmp-hf-dir "$FUNASR_BUILD/hf_text" \
  --outfile "$OUT_TXT"

"$PYTHON_BIN" "$FUNASR_LLAMA/tools/axera/convert_fun_asr_nano_to_gguf.py" "$FUNASR_ORIG" \
  --mode mmproj --outtype bf16 --model-name "Fun-ASR-Nano-2512" \
  --outfile "$OUT_MMP_BF16"

"$PYTHON_BIN" "$FUNASR_LLAMA/tools/axera/convert_fun_asr_nano_to_gguf.py" "$FUNASR_ORIG" \
  --mode mmproj --outtype q8_0 --model-name "Fun-ASR-Nano-2512" \
  --outfile "$OUT_MMP_Q8"

md5sum "$OUT_TXT" "$OUT_MMP_BF16" "$OUT_MMP_Q8" | tee "$FUNASR_ART/gguf.md5"
