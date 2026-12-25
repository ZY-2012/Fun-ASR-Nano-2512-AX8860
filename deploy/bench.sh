#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
export TMPDIR="$DIR/tmp"
mkdir -p "$TMPDIR" "$DIR/logs"

export GGML_AXERA_KERNEL_DIR="$DIR/kernels"
export GGML_AXERA_NO_DECODE_KV_COPY=1
export GGML_AXERA_DECODE_PROFILE=1
export FUNASR_CHUNK_SEC="${FUNASR_CHUNK_SEC:-30}"

echo "=== [1] Verify kernels.md5 ==="
(cd "$DIR/kernels" && md5sum -c kernels.md5)

echo "=== [2] CLI one-shot transcription on all clips ==="
for f in "$DIR/audio/"*.mp3; do
    base="$(basename "$f")"
    echo "--- CLI: $base ---"
    "$DIR/bin/llama-mtmd-cli" \
        -m "$DIR/fun-asr-nano-2512-bf16.gguf" \
        --mmproj "$DIR/mmproj-fun-asr-nano-2512-bf16.gguf" \
        --audio "$f" \
        -p "语音转写：<__media__>" \
        -c 4096 -ngl 99 -t 4 --temp 0 --top-k 1 -n 128 \
        2>"$DIR/logs/cli_${base}.err" | tee "$DIR/logs/cli_${base}.out"
done

echo "=== [3] Server verification ==="
PORT="${PORT:-18080}"
"$DIR/run.sh" --port "$PORT" >"$DIR/logs/server.log" 2>&1 &
SRV_PID=$!
trap 'kill "$SRV_PID" 2>/dev/null || true; wait "$SRV_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        break
    fi
    sleep 1
done

for f in "$DIR/audio/"*.mp3; do
    python3 "$DIR/client.py" "$f" --url "http://127.0.0.1:${PORT}"
done

echo "=== [4] Determinism check (zh.mp3 x3) ==="
for r in 1 2 3; do
    python3 "$DIR/client.py" "$DIR/audio/zh.mp3" --url "http://127.0.0.1:${PORT}"
done
