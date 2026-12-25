#!/usr/bin/env bash
# Download and verify dependencies for Fun-ASR-Nano-2512 AX8860 conversion and cross-compilation.
# Uses only relative paths under REPO_ROOT unless overridden via flags or env.local.sh.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

SOURCE_MODEL="${SOURCE_MODEL:-modelscope}"  # modelscope | hf
BSP_URL="${AXERA_BSP_URL:-}"
BSP_ARCHIVE=""
NPU_REPO_URL="${NPU_CODEBASE_URL:-}"
DO_TOOLCHAIN=1
DO_MODEL=1
DO_REPOS=1
DO_PREBUILT=0
SKIP_MODEL=0

usage() {
    cat <<'EOF'
Usage: bash model_convert/download_deps.sh [options]

Options:
  --source <modelscope|hf>   Original Fun-ASR-Nano-2512 download source (default: modelscope)
  --skip-model               Skip downloading original-model/
  --skip-toolchain           Skip downloading ARM GNU cross-compiler
  --skip-repos               Skip cloning llama.cpp and ax-dsl-kernels
  --bsp-url <URL>            Download AX8860 BSP archive (zip/tar.gz/tar.xz) from URL
  --bsp-archive <path>       Extract local AX8860 BSP archive into third_party/ax8860_bsp/
  --npu-repo-url <URL>       Git URL for npu-codebase (checks out pinned cad0db3d6 & 7913a059)
  --npu-cad <path>           Point NPU_CAD to an existing checkout (saved to hint only)
  --npu-791 <path>           Point NPU_791 to an existing checkout (saved to hint only)
  --prebuilt-only            Only download prebuilt package from HuggingFace into ./package/
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --source)        SOURCE_MODEL="$2"; shift 2 ;;
        --skip-model)    DO_MODEL=0; SKIP_MODEL=1; shift ;;
        --skip-toolchain) DO_TOOLCHAIN=0; shift ;;
        --skip-repos)    DO_REPOS=0; shift ;;
        --bsp-url)       BSP_URL="$2"; shift 2 ;;
        --bsp-archive)   BSP_ARCHIVE="$2"; shift 2 ;;
        --npu-repo-url)  NPU_REPO_URL="$2"; shift 2 ;;
        --npu-cad)       NPU_CAD="$2"; shift 2 ;;
        --npu-791)       NPU_791="$2"; shift 2 ;;
        --prebuilt-only) DO_TOOLCHAIN=0; DO_MODEL=0; DO_REPOS=0; DO_PREBUILT=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

mkdir -p "$THIRD_PARTY_DIR" "$FUNASR_SRC" "$FUNASR_ORIG"

sha256_check() {
    local file="$1" expected="$2"
    local actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum "$file" | awk '{print $1}')"
    else
        actual="$(shasum -a 256 "$file" | awk '{print $1}')"
    fi
    if [[ "$actual" != "$expected" ]]; then
        echo "ERROR: SHA256 mismatch for $file (expected $expected, got $actual)" >&2
        exit 1
    fi
    echo "  SHA256 OK: $file"
}

if [[ "$DO_PREBUILT" -eq 1 ]]; then
    echo "=== [Prebuilt] Downloading $HF_PREBUILT_REPO -> $FUNASR_PKG ==="
    mkdir -p "$FUNASR_PKG"
    "$PYTHON_BIN" - "$HF_PREBUILT_REPO" "$FUNASR_PKG" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo_id, out_dir = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo_id, local_dir=out_dir)
print("Downloaded prebuilt package to", out_dir)
PY
    exit 0
fi

# 1) Official FunAudioLLM/Fun-ASR-Nano-2512 weights
if [[ "$DO_MODEL" -eq 1 ]]; then
    echo "=== [1/5] Downloading FunAudioLLM/Fun-ASR-Nano-2512 ($SOURCE_MODEL) ==="
    EXPECTED_PT_SIZE=2127426538
    EXPECTED_PT_SHA256="81fec8616083c69377f3ceef36aba3655660ee0ca69a5d4a1e9810cd340ca499"
    if [[ "$SOURCE_MODEL" == "modelscope" ]]; then
        MS_BASE="https://www.modelscope.cn/models/FunAudioLLM/Fun-ASR-Nano-2512/resolve/master"
        mkdir -p "$FUNASR_ORIG/Qwen3-0.6B" "$FUNASR_ORIG/example"
        for f in config.yaml configuration.json multilingual.tiktoken; do
            if [[ ! -f "$FUNASR_ORIG/$f" ]]; then
                curl -fSL "$MS_BASE/$f" -o "$FUNASR_ORIG/$f"
            fi
        done
        for f in config.json generation_config.json merges.txt tokenizer.json tokenizer_config.json vocab.json; do
            if [[ ! -f "$FUNASR_ORIG/Qwen3-0.6B/$f" ]]; then
                curl -fSL "$MS_BASE/Qwen3-0.6B/$f" -o "$FUNASR_ORIG/Qwen3-0.6B/$f"
            fi
        done
        for f in zh.mp3 en.mp3 ja.mp3 yue.mp3 ko.mp3; do
            if [[ ! -f "$FUNASR_ORIG/example/$f" ]]; then
                curl -fSL "$MS_BASE/example/$f" -o "$FUNASR_ORIG/example/$f"
            fi
        done
        if [[ ! -f "$FUNASR_ORIG/model.pt" ]] || [[ "$(wc -c < "$FUNASR_ORIG/model.pt" | tr -d ' ')" != "$EXPECTED_PT_SIZE" ]]; then
            echo "  Downloading model.pt (~2.13 GB, resumable)..."
            curl -fSL -C - "$MS_BASE/model.pt" -o "$FUNASR_ORIG/model.pt"
        fi
    elif [[ "$SOURCE_MODEL" == "hf" ]]; then
        "$PYTHON_BIN" - "$FUNASR_ORIG" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id="FunAudioLLM/Fun-ASR-Nano-2512", local_dir=sys.argv[1])
PY
    else
        echo "ERROR: --source must be 'modelscope' or 'hf'" >&2
        exit 1
    fi
    sha256_check "$FUNASR_ORIG/model.pt" "$EXPECTED_PT_SHA256"
elif [[ "$SKIP_MODEL" -eq 1 ]]; then
    echo "=== [1/5] Skipped original model download ==="
fi

# 2) Clone llama.cpp and ax-dsl-kernels (fun-asr-nano branches)
if [[ "$DO_REPOS" -eq 1 ]]; then
    echo "=== [2/5] Fetching llama.cpp ($LLAMA_BRANCH) and ax-dsl-kernels ($AXDSL_BRANCH) ==="
    if [[ ! -d "$FUNASR_LLAMA/.git" ]]; then
        git clone --depth 10 -b "$LLAMA_BRANCH" "$LLAMA_REPO_URL" "$FUNASR_LLAMA"
    else
        echo "  llama.cpp already present: $(git -C "$FUNASR_LLAMA" rev-parse --short HEAD)"
    fi
    if [[ ! -d "$FUNASR_AXDSL/.git" ]]; then
        git clone --depth 10 -b "$AXDSL_BRANCH" "$AXDSL_REPO_URL" "$FUNASR_AXDSL"
    else
        echo "  ax-dsl-kernels already present: $(git -C "$FUNASR_AXDSL" rev-parse --short HEAD)"
    fi
fi

# 3) Download official ARM GNU Toolchain 13.2.Rel1 (x86_64 -> aarch64-none-linux-gnu)
if [[ "$DO_TOOLCHAIN" -eq 1 ]]; then
    echo "=== [3/5] Checking ARM GNU cross-compiler ==="
    if [[ -x "$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc" ]]; then
        echo "  Found: $ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc"
    else
        TC_URL="${ARM_TOOLCHAIN_URL:-https://developer.arm.com/-/media/Files/downloads/gnu/13.2.rel1/binrel/arm-gnu-toolchain-13.2.rel1-x86_64-aarch64-none-linux-gnu.tar.xz}"
        TC_TAR="$THIRD_PARTY_DIR/${ARM_TOOLCHAIN_NAME}.tar.xz"
        echo "  Downloading ARM GNU Toolchain 13.2.Rel1 (~1.1 GB, resumable)..."
        curl -fSL -C - "$TC_URL" -o "$TC_TAR"
        echo "  Extracting to $THIRD_PARTY_DIR ..."
        tar -xf "$TC_TAR" -C "$THIRD_PARTY_DIR"
        if [[ ! -x "$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc" ]]; then
            # Handle minor case difference (rel1 vs Rel1)
            FOUND_DIR="$(find "$THIRD_PARTY_DIR" -maxdepth 1 -type d -iname 'arm-gnu-toolchain-13.2*' | head -n 1 || true)"
            if [[ -n "$FOUND_DIR" && "$FOUND_DIR" != "$ARM_TOOLCHAIN" ]]; then
                mv "$FOUND_DIR" "$ARM_TOOLCHAIN"
            fi
        fi
        test -x "$ARM_TOOLCHAIN/bin/aarch64-none-linux-gnu-gcc"
        echo "  Installed: $ARM_TOOLCHAIN"
    fi
fi

# 4) AX8860 BSP (arm64_glibc: include/ax_engine_api.h + lib/libax_engine.so + lib/libax_sys.so)
echo "=== [4/5] Checking AX8860 BSP (arm64_glibc) ==="
extract_bsp() {
    local archive="$1" dest="$THIRD_PARTY_DIR/ax8860_bsp"
    mkdir -p "$dest"
    case "$archive" in
        *.zip)              unzip -q -o "$archive" -d "$dest" ;;
        *.tar.gz|*.tgz)     tar -xzf "$archive" -C "$dest" ;;
        *.tar.xz)           tar -xJf "$archive" -C "$dest" ;;
        *.tar.bz2)          tar -xjf "$archive" -C "$dest" ;;
        *.7z)               7z x -y -o"$dest" "$archive" ;;
        *)                  echo "ERROR: Unsupported BSP archive format: $archive" >&2; exit 1 ;;
    esac
}
if [[ -n "$BSP_ARCHIVE" ]]; then
    extract_bsp "$BSP_ARCHIVE"
elif [[ -n "$BSP_URL" && ! -f "$AXERA_BSP/include/ax_engine_api.h" ]]; then
    BSP_DL="$THIRD_PARTY_DIR/$(basename "${BSP_URL%%\?*}")"
    echo "  Downloading BSP from $BSP_URL ..."
    curl -fSL -C - "$BSP_URL" -o "$BSP_DL"
    extract_bsp "$BSP_DL"
fi

if [[ -f "$AXERA_BSP/include/ax_engine_api.h" && -f "$AXERA_BSP/lib/libax_engine.so" ]]; then
    echo "  Found AX8860 BSP: $AXERA_BSP"
else
    cat <<EOF
  [MISSING] AX8860 BSP (arm64_glibc) not found at: $AXERA_BSP
  Axera BSP is distributed via the Axera SDK portal (no anonymous public URL).
  Provide it using one of:
    1) bash model_convert/download_deps.sh --bsp-url <URL>
    2) bash model_convert/download_deps.sh --bsp-archive <path/to/arm64_glibc.zip>
    3) Set export AXERA_BSP="<path/to/arm64_glibc>" in model_convert/env.local.sh
EOF
fi

# 5) Axera NPU DSL toolchains (npu-codebase: cad0db3d6 & 7913a059)
echo "=== [5/5] Checking NPU DSL toolchains (npu-codebase) ==="
if [[ -n "$NPU_REPO_URL" ]]; then
    BASE_NPU="$THIRD_PARTY_DIR/npu-codebase-base"
    if [[ ! -d "$BASE_NPU/.git" ]]; then
        git clone "$NPU_REPO_URL" "$BASE_NPU"
    fi
    if [[ ! -d "$NPU_CAD" ]]; then
        git -C "$BASE_NPU" worktree add --detach "$NPU_CAD" "$NPU_CAD_COMMIT"
    fi
    if [[ ! -d "$NPU_791" ]]; then
        git -C "$BASE_NPU" worktree add --detach "$NPU_791" "$NPU_791_COMMIT"
    fi
fi

NPU_MISSING=0
if [[ -d "$NPU_CAD/axnn" && -d "$NPU_CAD/sgl-kernel-axera" ]]; then
    echo "  Found NPU_CAD: $NPU_CAD"
else
    echo "  [MISSING] NPU_CAD (commit $NPU_CAD_COMMIT) not found at: $NPU_CAD"
    NPU_MISSING=1
fi
if [[ -d "$NPU_791/axnn" && -d "$NPU_791/sgl-kernel-axera" ]]; then
    echo "  Found NPU_791: $NPU_791"
else
    echo "  [MISSING] NPU_791 (commit $NPU_791_COMMIT) not found at: $NPU_791"
    NPU_MISSING=1
fi
if [[ "$NPU_MISSING" -eq 1 ]]; then
    cat <<EOF
  Axera npu-codebase requires SDK/internal repository access (no anonymous public URL).
  Provide it using one of:
    1) bash model_convert/download_deps.sh --npu-repo-url <git-url>
    2) Set NPU_CAD and NPU_791 in model_convert/env.local.sh
    3) Or skip kernel compilation and use prebuilt kernels:
       bash model_convert/download_deps.sh --prebuilt-only
EOF
fi
