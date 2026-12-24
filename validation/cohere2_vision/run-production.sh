#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
worktree=$(git -C "$script_dir" rev-parse --show-toplevel)
[[ $(git -C "$worktree" branch --show-current) == issue-72871-cohere2-vision-b300-validation ]] || {
  echo 'Run from the B300 validation branch' >&2
  exit 1
}
[[ ${VLLM_IMAGE:-} == *@sha256:* ]] || {
  echo 'Set VLLM_IMAGE to the immutable digest in the build artifact' >&2
  exit 1
}

case ${1:-} in
  results)
    destination=${2:-"$PWD/production-results"}
    mkdir -p "$destination"
    uvx --from modal==1.7.1 modal volume get \
      vllm-cohere2-vision-production-results / "$destination"
    ;;
  stage)
    cd "$worktree"
    uvx --from modal==1.7.1 modal run "$script_dir/production_app.py::stage_model"
    ;;
  smoke|full)
    [[ ${VLLM_MODAL_GPU_APPROVED:-} == 1 ]] || {
      echo 'GPU allocation requires VLLM_MODAL_GPU_APPROVED=1' >&2
      exit 1
    }
    cd "$worktree"
    uvx --from modal==1.7.1 modal run "$script_dir/production_app.py::main" --mode "$1"
    ;;
  *)
    echo 'Usage: run-production.sh {stage|smoke|full|results [directory]}' >&2
    exit 1
    ;;
esac
