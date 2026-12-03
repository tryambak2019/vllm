#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

readonly build_dir=/workspace/vllm/build-targeted-gptq
readonly variants=/opt/vllm-variants
readonly pr_source=/opt/q_gemm.pr-head.cu
readonly pr_sha=f56fb3cd6691398bd0520d02fe1b51fad068d1c2

python_path=$(
  .venv/bin/python -c 'import sys; print(":".join(sys.path))'
)

cmake -S . -B "$build_dir" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DVLLM_TARGET_DEVICE=cuda \
  -DVLLM_PYTHON_EXECUTABLE=/workspace/vllm/.venv/bin/python \
  -DVLLM_PYTHON_PATH="$python_path" \
  -DFETCHCONTENT_BASE_DIR=/workspace/vllm/.deps \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DNVCC_THREADS=1 \
  -DCMAKE_JOB_POOL_COMPILE=compile \
  -DCMAKE_JOB_POOLS=compile=2

mkdir -p "$variants/fused" "$variants/reconstruct"

build_variant() {
  local variant=$1
  local patch_file=$2
  local extension

  cp "$pr_source" csrc/quantization/gptq/q_gemm.cu
  git apply --check "$patch_file"
  git apply "$patch_file"
  cmake --build "$build_dir" --target _C_stable_libtorch --parallel 2
  extension=$(find "$build_dir" -type f \
    -name '_C_stable_libtorch*.so' -print -quit)
  test -n "$extension"
  cp "$extension" "$variants/$variant/"
  printf '%s\n' "$pr_sha" >"$variants/$variant/commit"
  sha256sum "$variants/$variant/$(basename "$extension")" \
    >"$variants/$variant/SHA256SUM"
}

build_variant fused .github/pr-67794/force-fused.patch
build_variant reconstruct .github/pr-67794/force-reconstruct.patch

extension_name=$(find "$variants/fused" -maxdepth 1 \
  -name '_C_stable_libtorch*.so' -exec basename {} \; -quit)
active_extension=$(find vllm -maxdepth 1 \
  -name '_C_stable_libtorch*.so' -print -quit)
test -n "$extension_name"
test -n "$active_extension"
test "$(sha256sum "$variants/fused/$extension_name" | cut -d' ' -f1)" != \
  "$(sha256sum "$variants/reconstruct/$extension_name" | cut -d' ' -f1)"
cp "$variants/reconstruct/$extension_name" "$active_extension"
printf '%s\n' "$active_extension" >"$variants/extension-path"
