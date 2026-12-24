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
      --arg harness "$(git -C "$worktree" rev-parse HEAD)" \
      --arg app "$(shasum -a 256 "$script_dir/production_app.py" | cut -d ' ' -f1)" \
      --arg scorer "$(shasum -a 256 "$script_dir/production_ppl.py" | cut -d ' ' -f1)" \
      '.image == $image and .product_commit == $product and
       .harness_commit == $harness and .harness_sha256 == $app and
       .scorer_sha256 == $scorer and .cuda_architecture == "10.3"' \
      "$VLLM_PROVENANCE" > /dev/null || {
      echo 'Image provenance does not match this validation checkout' >&2
      exit 1
    }
    cd "$worktree"
    uvx --from modal==1.7.1 modal run "$script_dir/production_app.py::stage_model"
    ;;
  smoke|full)
    [[ ${VLLM_IMAGE:-} =~ ^ghcr\.io/tryambak2019/vllm-cohere2-vision@sha256:[0-9a-f]{64}$ ]] || {
      echo 'Set VLLM_IMAGE to the runnable digest in the build artifact' >&2
      exit 1
    }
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
