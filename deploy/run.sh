#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
export TMPDIR="$DIR/tmp"
mkdir -p "$TMPDIR" "$DIR/logs"

export GGML_AXERA_KERNEL_DIR="$DIR/kernels"
export GGML_AXERA_NO_DECODE_KV_COPY=1
export GGML_AXERA_DECODE_PROFILE=1
export FUNASR_CHUNK_SEC="${FUNASR_CHUNK_SEC:-30}"

MODEL="${MODEL:-$DIR/fun-asr-nano-2512-bf16.gguf}"
MMPROJ="${MMPROJ:-$DIR/mmproj-fun-asr-nano-2512-bf16.gguf}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
THREADS="${THREADS:-4}"

exec "$DIR/bin/llama-server" \
    -m "$MODEL" \
    --mmproj "$MMPROJ" \
    -c "$CTX" \
    -ngl 99 \
    -np 1 \
    -t "$THREADS" \
    --no-warmup \
    --host "$HOST" \
    --port "$PORT" \
    "$@"
