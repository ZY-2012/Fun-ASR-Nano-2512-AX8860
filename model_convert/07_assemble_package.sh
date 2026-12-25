#!/usr/bin/env bash
# Step 7: Assemble self-contained AX8860 board deployment package under ./package/.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

PKG="$FUNASR_PKG"
mkdir -p "$PKG/bin" "$PKG/kernels" "$PKG/audio" "$PKG/ref"

# 1. Static AArch64 binaries
for b in llama-mtmd-cli llama-server llama-completion; do
    cp "$FUNASR_BUILD/llama-axera-arm64/bin/$b" "$PKG/bin/$b"
    chmod +x "$PKG/bin/$b"
done

# 2. GGUF weights
cp "$FUNASR_ART/fun-asr-nano-2512-bf16.gguf"        "$PKG/"
cp "$FUNASR_ART/mmproj-fun-asr-nano-2512-bf16.gguf" "$PKG/"
if [[ -f "$FUNASR_ART/mmproj-fun-asr-nano-2512-q8_0.gguf" ]]; then
    cp "$FUNASR_ART/mmproj-fun-asr-nano-2512-q8_0.gguf" "$PKG/"
fi

# 3. NPU kernels + layout + manifest + md5
cp "$FUNASR_KDIR/fun_asr_nano_audio_enc_bf16_npu4.axmodel"          "$PKG/kernels/"
cp "$FUNASR_KDIR/fun_asr_nano_prefill256_mx8_c4096_npu4.axmodel"    "$PKG/kernels/"
cp "$FUNASR_KDIR/fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.axmodel" "$PKG/kernels/"
cp "$FUNASR_KDIR/fun_asr_nano_decode_g28_mx8_lm8_c4096_npu4.layout"  "$PKG/kernels/"
cp "$FUNASR_KDIR/manifest.json" "$PKG/kernels/"
cp "$FUNASR_KDIR/kernels.md5"   "$PKG/kernels/"

# 4. Sample audio clips + host golden summary
cp "$FUNASR_ORIG/example/"*.mp3 "$PKG/audio/" 2>/dev/null || true
if [[ -f "$FUNASR_ART/host_golden/summary.json" ]]; then
    cp "$FUNASR_ART/host_golden/summary.json" "$PKG/ref/host_golden_summary.json"
fi

# 5. Deployment scripts
cp "$REPO_ROOT/deploy/run.sh"    "$PKG/run.sh"
cp "$REPO_ROOT/deploy/client.py" "$PKG/client.py"
cp "$REPO_ROOT/deploy/bench.sh"  "$PKG/bench.sh"
chmod +x "$PKG/run.sh" "$PKG/client.py" "$PKG/bench.sh"

# 6. Provenance metadata
LLAMA_SHA="$(git -C "$FUNASR_LLAMA" rev-parse --short HEAD 2>/dev/null || echo unknown)"
AXDSL_SHA="$(git -C "$FUNASR_AXDSL" rev-parse --short HEAD 2>/dev/null || echo unknown)"
cat > "$PKG/BIN_COMMIT" <<EOF
llama.cpp: $LLAMA_REPO_URL (branch: $LLAMA_BRANCH, commit: $LLAMA_SHA)
ax-dsl-kernels: $AXDSL_REPO_URL (branch: $AXDSL_BRANCH, commit: $AXDSL_SHA)
base_model: FunAudioLLM/Fun-ASR-Nano-2512
EOF

echo "=== Assembled package at $PKG ==="
ls -lh "$PKG" "$PKG/bin" "$PKG/kernels"
