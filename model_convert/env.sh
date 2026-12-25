#!/usr/bin/env bash
# Shared relative-path environment for Fun-ASR-Nano-2512 on AX8860.
# Do NOT hardcode machine-specific absolute paths here.
# Copy env.sh.example -> env.local.sh to override locations locally.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="${REPO_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

if [[ -f "$SCRIPT_DIR/env.local.sh" ]]; then
    # shellcheck source=/dev/null
    source "$SCRIPT_DIR/env.local.sh"
fi

# Workspace directories (relative to REPO_ROOT by default)
export FUNASR_ORIG="${FUNASR_ORIG:-$REPO_ROOT/original-model}"
export FUNASR_SRC="${FUNASR_SRC:-$REPO_ROOT/src}"
export FUNASR_LLAMA="${FUNASR_LLAMA:-$FUNASR_SRC/llama.cpp}"
export FUNASR_AXDSL="${FUNASR_AXDSL:-$FUNASR_SRC/ax-dsl-kernels}"
export FUNASR_BUILD="${FUNASR_BUILD:-$REPO_ROOT/build}"
export FUNASR_KDIR="${FUNASR_KDIR:-$FUNASR_BUILD/kernels}"
export FUNASR_ART="${FUNASR_ART:-$REPO_ROOT/artifacts}"
export FUNASR_PKG="${FUNASR_PKG:-$REPO_ROOT/package}"
export CLEAN_SGL="${CLEAN_SGL:-$FUNASR_BUILD/clean_sgl}"

# Pinned source repositories & revisions
export LLAMA_REPO_URL="${LLAMA_REPO_URL:-https://github.com/ZY-2012/llama.cpp.git}"
export LLAMA_BRANCH="${LLAMA_BRANCH:-fun-asr-nano}"
export AXDSL_REPO_URL="${AXDSL_REPO_URL:-https://github.com/ZY-2012/ax-dsl-kernels.git}"
export AXDSL_BRANCH="${AXDSL_BRANCH:-fun-asr-nano}"
export HF_PREBUILT_REPO="${HF_PREBUILT_REPO:-HY-2012/Fun-ASR-Nano-2512-AX8860-llama.cpp}"

# Official Python environment (must contain torch, transformers, funasr, onnx, axnn)
export PYTHON_BIN="${PYTHON_BIN:-python3}"

# Cross-compilation toolchain & AX8860 BSP (populated by download_deps.sh or env.local.sh)
export THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-$REPO_ROOT/third_party}"
export ARM_TOOLCHAIN_NAME="${ARM_TOOLCHAIN_NAME:-arm-gnu-toolchain-13.2.Rel1-x86_64-aarch64-none-linux-gnu}"
export ARM_TOOLCHAIN="${ARM_TOOLCHAIN:-$THIRD_PARTY_DIR/$ARM_TOOLCHAIN_NAME}"
export AXERA_BSP="${AXERA_BSP:-$THIRD_PARTY_DIR/ax8860_bsp/arm64_glibc}"

# Axera NPU DSL toolchains (two pinned commits from npu-codebase)
export NPU_CAD_COMMIT="${NPU_CAD_COMMIT:-cad0db3d682d9c1d8e1761b8f119e1a25531a04a}"
export NPU_791_COMMIT="${NPU_791_COMMIT:-7913a05994e9eda53a864fa5b487ec918b1f7b91}"
export NPU_CAD="${NPU_CAD:-$THIRD_PARTY_DIR/npu-codebase-cad}"
export NPU_791="${NPU_791:-$THIRD_PARTY_DIR/npu-codebase-791}"

# Optional board deployment variables (set in env.local.sh or command line)
export BOARD="${BOARD:-}"
export BOARD_DIR="${BOARD_DIR:-fun-asr-nano-2512}"
