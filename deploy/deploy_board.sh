#!/usr/bin/env bash
# Deploy ./package/ to an AX8860 board over SSH (no hardcoded IP, password, or path).
# Usage: BOARD=root@<board-ip> BOARD_DIR=<remote-dir> bash deploy/deploy_board.sh
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../model_convert/env.sh"

if [[ -z "${BOARD:-}" ]]; then
    echo "ERROR: BOARD is not set. Example: BOARD=root@<board-ip> BOARD_DIR=fun-asr-nano-2512 bash deploy/deploy_board.sh" >&2
    exit 1
fi
if [[ ! -d "$FUNASR_PKG" ]]; then
    echo "ERROR: package directory not found at $FUNASR_PKG" >&2
    echo "Run model_convert/07_assemble_package.sh or model_convert/download_deps.sh --prebuilt-only first." >&2
    exit 1
fi

echo "=== Deploying $FUNASR_PKG -> $BOARD:$BOARD_DIR ==="
ssh "$BOARD" "mkdir -p '$BOARD_DIR'"
if command -v rsync >/dev/null 2>&1; then
    rsync -avz --progress "$FUNASR_PKG/" "$BOARD:$BOARD_DIR/"
else
    scp -r "$FUNASR_PKG"/* "$BOARD:$BOARD_DIR/"
fi
ssh "$BOARD" "chmod +x '$BOARD_DIR/run.sh' '$BOARD_DIR/bench.sh' '$BOARD_DIR/client.py' '$BOARD_DIR/bin/'*"
echo "=== Done. Run on board: cd '$BOARD_DIR' && bash ./bench.sh ==="
