#!/usr/bin/env bash
# Resolve the immutable GHCR image and drive bounded Modal validation.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
readonly script_dir
worktree=$(git -C "$script_dir" rev-parse --show-toplevel)
readonly worktree
readonly workflow_file='nemotron-parse35-modal-image.yml'
readonly runtime_lock="$script_dir/runtime-image.json"
readonly results_volume='vllm-parse35-results'
modal=(uvx --from modal==1.7.1 modal)

usage() {
  cat <<'EOF'
Usage: run-modal.sh MODE

Modes:
  status           Show the latest image workflow run.
  wait-image       Print the locked immutable runtime image and source commit.
  preflight        Check GitHub, public GHCR pull, source, and Modal auth (no GPU).
  stage            Cache pinned model, dataset, and image asset (no GPU).
  validate-ppl     Compare device normalization off/on PPL on one L40S.
  validate-reference-ppl
                   Compare Transformers and both vLLM modes on one L40S.
  validate-parity  Run the committed HF/vLLM generation parity test on one L40S.
  get-results      Download the private result volume (no GPU).

GPU modes require VLLM_MODAL_GPU_APPROVED=1. An image override must use an
immutable @sha256 digest and set VLLM_RUNTIME_SOURCE_COMMIT to its 40-character
source commit. Modal credentials stay in the local Modal profile.
EOF
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null || fail "$1 is required"; }

mode=${1:-}
case "$mode" in -h|--help|help|'') usage; exit 0 ;; esac

for command in curl gh git jq uvx; do require_command "$command"; done

origin_url=$(git -C "$worktree" remote get-url origin)
case "$origin_url" in
  https://github.com/*) repository=${origin_url#https://github.com/} ;;
  git@github.com:*) repository=${origin_url#git@github.com:} ;;
  ssh://git@github.com/*) repository=${origin_url#ssh://git@github.com/} ;;
  *) fail "origin is not a GitHub repository: $origin_url" ;;
esac
repository=${repository%.git}
[[ "$repository" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || \
  fail "invalid GitHub repository: $repository"
owner=${repository%%/*}
branch=$(git -C "$worktree" branch --show-current)
[[ -n "$branch" ]] || fail 'run from a branch worktree'
registry_path="${owner}/vllm-nemotron-parse35"

github_api() {
  gh api -H 'Accept: application/vnd.github+json' \
    -H 'X-GitHub-Api-Version: 2022-11-28' "$1"
}

latest_run_json() {
  if [[ -n ${GITHUB_RUN_ID:-} ]]; then
    github_api "repos/$repository/actions/runs/$GITHUB_RUN_ID"
    return
  fi
  github_api \
    "repos/$repository/actions/workflows/$workflow_file/runs?branch=$branch&per_page=20" | \
    jq -c --arg branch "$branch" \
      '[.workflow_runs[] | select(.head_branch == $branch)][0] // empty'
}

print_run() {
  jq -r '"run=\(.id) status=\(.status) conclusion=\(.conclusion // "-")\n" +
    "commit=\(.head_sha)\nurl=\(.html_url)"'
}

registry_token() {
  curl -fsSL "https://ghcr.io/token?scope=repository:$registry_path:pull" | \
    jq -r '.token // empty'
}

resolve_image_info() {
  if [[ -n ${VLLM_IMAGE:-} ]]; then
    [[ "$VLLM_IMAGE" =~ @sha256:[0-9a-f]{64}$ ]] || \
      fail 'VLLM_IMAGE must be immutable'
    [[ ${VLLM_RUNTIME_SOURCE_COMMIT:-} =~ ^[0-9a-f]{40}$ ]] || \
      fail 'VLLM_RUNTIME_SOURCE_COMMIT is required with VLLM_IMAGE'
    jq -nc --arg image "$VLLM_IMAGE" \
      --arg source "$VLLM_RUNTIME_SOURCE_COMMIT" \
      '{image:$image,source_commit:$source}'
    return
  fi
  jq -ec '
    select(.image | test("@sha256:[0-9a-f]{64}$"))
    | select(.source_commit | test("^[0-9a-f]{40}$"))
    | {image, source_commit}' "$runtime_lock" || fail 'invalid runtime image lock'
}

verify_public_image() {
  local image_ref=$1 token digest
  digest=${image_ref##*@}
  token=$(registry_token)
  [[ -n "$token" ]] || fail 'GHCR image is not anonymously readable'
  curl -fsSL -o /dev/null \
    -H "Authorization: Bearer $token" \
    -H 'Accept: application/vnd.oci.image.manifest.v1+json' \
    "https://ghcr.io/v2/$registry_path/manifests/$digest"
}

verify_runtime_source() {
  local source_commit=$1
  [[ -z $(git -C "$worktree" status --porcelain) ]] || \
    fail 'worktree must be clean so harness provenance is reproducible'
  git -C "$worktree" cat-file -e "$source_commit^{commit}" || \
    fail "runtime source commit is unavailable: $source_commit"
  git -C "$worktree" merge-base --is-ancestor "$source_commit" HEAD || \
    fail 'runtime source commit is not an ancestor of the harness commit'
  git -C "$worktree" diff --quiet "$source_commit"..HEAD -- \
    CMakeLists.txt cmake csrc docker/Dockerfile pyproject.toml requirements rust \
    setup.py tests/models/multimodal/generation/test_nemotron_parse_35.py \
    tools vllm || fail 'runtime inputs changed after the locked image source'
}

harness_sha256() {
  if command -v sha256sum >/dev/null; then
    git -C "$worktree" archive HEAD validation/nemotron_parse35 | \
      sha256sum | awk '{print $1}'
  else
    git -C "$worktree" archive HEAD validation/nemotron_parse35 | \
      shasum -a 256 | awk '{print $1}'
  fi
}

ensure_modal_auth() { "${modal[@]}" profile current >/dev/null; }

run_modal() {
  local entrypoint=$1 image_info image_ref runtime_source harness_commit harness_hash
  local -a run_args=(run)
  shift
  image_info=$(resolve_image_info)
  image_ref=$(jq -r '.image' <<<"$image_info")
  runtime_source=$(jq -r '.source_commit' <<<"$image_info")
  verify_public_image "$image_ref"
  verify_runtime_source "$runtime_source"
  harness_commit=$(git -C "$worktree" rev-parse HEAD)
  harness_hash=$(harness_sha256)
  if [[ ${VLLM_MODAL_DETACH:-} == 1 ]]; then
    run_args+=(--detach)
  fi
  printf 'Modal runtime=%s harness=%s image=%s detached=%s\n' \
    "$runtime_source" "$harness_commit" "$image_ref" \
    "${VLLM_MODAL_DETACH:-0}" >&2
  (cd "$worktree" && \
    VLLM_IMAGE="$image_ref" VLLM_RUNTIME_SOURCE_COMMIT="$runtime_source" \
    VLLM_HARNESS_COMMIT="$harness_commit" VLLM_HARNESS_SHA256="$harness_hash" \
    "${modal[@]}" "${run_args[@]}" "$script_dir/modal_app.py::$entrypoint" "$@")
}

case "$mode" in
  status)
    run=$(latest_run_json)
    [[ -n "$run" ]] || fail 'no matching image workflow run found'
    print_run <<<"$run"
    ;;
  wait-image)
    resolve_image_info | jq .
    ;;
  preflight)
    ensure_modal_auth
    image_info=$(resolve_image_info)
    image_ref=$(jq -r '.image' <<<"$image_info")
    runtime_source=$(jq -r '.source_commit' <<<"$image_info")
    verify_public_image "$image_ref"
    verify_runtime_source "$runtime_source"
    printf 'CPU-only preflight passed: %s (runtime %s, harness %s)\n' \
      "$image_ref" "$runtime_source" "$(git -C "$worktree" rev-parse HEAD)"
    ;;
  stage)
    ensure_modal_auth
    run_modal stage
    ;;
  validate-ppl|validate-reference-ppl|validate-parity)
    [[ ${VLLM_MODAL_GPU_APPROVED:-} == 1 ]] || \
      fail 'set VLLM_MODAL_GPU_APPROVED=1 only after explicit GPU approval'
    ensure_modal_auth
    suite=${mode#validate-}
    VLLM_MODAL_DETACH=1 run_modal main --gpu L40S --suite "$suite"
    ;;
  get-results)
    ensure_modal_auth
    destination=${2:-${MODAL_RESULTS_DIR:-"$worktree/../vllm-parse35-results"}}
    mkdir -p "$destination"
    "${modal[@]}" volume get "$results_volume" / "$destination"
    printf 'Evidence downloaded to %s\n' "$destination"
    ;;
  *) fail "unknown mode: $mode" ;;
esac
