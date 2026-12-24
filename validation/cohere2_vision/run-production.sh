#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
worktree=$(git -C "$script_dir" rev-parse --show-toplevel)
[[ $(git -C "$worktree" branch --show-current) == issue-72871-cohere2-vision-b300-validation ]] || {
  echo 'Run from the B300 validation branch' >&2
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
    [[ ${VLLM_IMAGE:-} =~ ^ghcr\.io/tryambak2019/vllm-cohere2-vision@sha256:[0-9a-f]{64}$ ]] || {
      echo 'Set VLLM_IMAGE to the runnable digest in the build artifact' >&2
      exit 1
    }
    [[ -f ${VLLM_PROVENANCE:-} ]] || {
      echo 'Set VLLM_PROVENANCE to the downloaded image-provenance.json' >&2
      exit 1
    }
    jq -e \
      --arg image "$VLLM_IMAGE" \
      --arg product '1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb' \
      '.image == $image and .product_commit == $product and
       .cuda_architecture == "10.3" and
       (.workflow_url | startswith("https://github.com/tryambak2019/vllm/actions/runs/"))' \
      "$VLLM_PROVENANCE" > /dev/null || {
      echo 'Image provenance does not match this validation checkout' >&2
      exit 1
    }
    cd "$worktree"
    uvx --from modal==1.7.1 modal run "$script_dir/production_app.py::stage_model"
    ;;
  inference|inference-smoke|ppl-smoke|ppl-full)
    [[ ${VLLM_IMAGE:-} =~ ^ghcr\.io/tryambak2019/vllm-cohere2-vision@sha256:[0-9a-f]{64}$ ]] || {
      echo 'Set VLLM_IMAGE to the runnable digest in the build artifact' >&2
      exit 1
    }
    [[ ${VLLM_MODAL_GPU_APPROVED:-} == 1 ]] || {
      echo 'GPU allocation requires VLLM_MODAL_GPU_APPROVED=1' >&2
      exit 1
    }
    if [[ $1 == ppl-* && ${VLLM_PPL_REVIEWER_REQUESTED:-} != 1 ]]; then
      echo 'PPL requires VLLM_PPL_REVIEWER_REQUESTED=1 after reviewer request' >&2
      exit 1
    fi
    cd "$worktree"
    uvx --from modal==1.7.1 modal run "$script_dir/production_app.py::main" --mode "$1"
    ;;
  *)
    echo 'Usage: run-production.sh {stage|inference|inference-smoke|ppl-smoke|ppl-full|results [directory]}' >&2
    exit 1
    ;;
esac
