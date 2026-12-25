#!/usr/bin/env bash
# Step 6: Build x86 host CPU verification binary and/or static ARM64 AX8860 binaries.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

MODE="${1:-all}"  # host | arm64 | all
JOBS="${JOBS:-$(command -v nproc >/dev/null 2>&1 && nproc || echo 8)}"

if [[ "$MODE" == "host" || "$MODE" == "all" ]]; then
    echo "=== Building x86 host CPU llama-mtmd-cli ==="
    cmake -S "$FUNASR_LLAMA" -B "$FUNASR_BUILD/llama-host" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_AXERA=OFF \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=OFF
    cmake --build "$FUNASR_BUILD/llama-host" --target llama-mtmd-cli -j"$JOBS"
    ls -lh "$FUNASR_BUILD/llama-host/bin/llama-mtmd-cli"
fi

if [[ "$MODE" == "arm64" || "$MODE" == "all" ]]; then
    if [[ ! -x "$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc" ]]; then
        echo "ERROR: ARM64 compiler not found at $ARM_TOOLCHAIN" >&2
        echo "Run: bash model_convert/download_deps.sh" >&2
        exit 1
    fi
    if [[ ! -f "$AXERA_BSP/include/ax_engine_api.h" ]]; then
        echo "ERROR: AX8860 BSP not found at $AXERA_BSP" >&2
        echo "Run: bash model_convert/download_deps.sh --bsp-archive <path/to/arm64_glibc.zip>" >&2
        exit 1
    fi
    echo "=== Cross-compiling ARM64 static AX8860 llama.cpp binaries ==="
    cmake -S "$FUNASR_LLAMA" -B "$FUNASR_BUILD/llama-axera-arm64" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_SYSTEM_NAME=Linux \
        -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
        -DCMAKE_C_COMPILER="$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc" \
        -DCMAKE_CXX_COMPILER="$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-g++" \
        -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_CURL=OFF \
        -DGGML_AXERA=ON \
        -DGGML_AXERA_BSP_DIR="$AXERA_BSP"
    cmake --build "$FUNASR_BUILD/llama-axera-arm64" \
        --target llama-mtmd-cli llama-server llama-completion -j"$JOBS"
    ls -lh "$FUNASR_BUILD/llama-axera-arm64/bin/llama-mtmd-cli" \
           "$FUNASR_BUILD/llama-axera-arm64/bin/llama-server" \
           "$FUNASR_BUILD/llama-axera-arm64/bin/llama-completion"
fi
