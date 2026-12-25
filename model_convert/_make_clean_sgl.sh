#!/usr/bin/env bash
# Extract a pristine copy of sgl_kernel_axera from NPU_CAD git HEAD
# so unrelated local edits in a shared npu-codebase tree never leak into builds.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

if [[ ! -f "$CLEAN_SGL/sgl_kernel_axera/__init__.py" ]]; then
  rm -rf "$CLEAN_SGL"
  mkdir -p "$CLEAN_SGL"
  git -C "$NPU_CAD" archive HEAD sgl-kernel-axera/python/sgl_kernel_axera \
    | tar -x -C "$CLEAN_SGL" --strip-components=2
  echo "Created pristine sgl_kernel_axera overlay at $CLEAN_SGL"
fi
