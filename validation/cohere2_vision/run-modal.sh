#!/usr/bin/env bash
# Resolve the public immutable image and drive the bounded Modal validation.

set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
readonly script_dir
worktree=$(git -C "$script_dir" rev-parse --show-toplevel)
readonly worktree
readonly workflow_file='cohere2-vision-modal-image.yml'
readonly results_volume='vllm-cohere2-vision-results'
poll_seconds=${GITHUB_POLL_SECONDS:-15}
modal=(uvx --from modal==1.7.1 modal)

usage() {
  cat <<'EOF'
Usage: run-modal.sh {status|wait-image|preflight|stage|validate|get-results}

  status       Show the latest image workflow run.
  wait-image   Wait for success and print the immutable AMD64 image.
  preflight    Check GitHub, public GHCR pull, and Modal auth (no GPU).
  stage        Cache pinned model and dataset revisions (no GPU).
  validate     Run the exact committed two-case PPL pytest on one L4.
  get-results  Download the persistent result volume (no GPU).

validate requires VLLM_MODAL_GPU_APPROVED=1. VLLM_IMAGE may override image
lookup, but it must contain @sha256:. Modal credentials remain in the local
Modal profile and are never sent to GitHub or GHCR.
EOF
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null || fail "$1 is required"; }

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
image_repo="ghcr.io/${owner}/vllm-cohere2-vision"
registry_path="${owner}/vllm-cohere2-vision"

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

wait_for_run() {
  local run run_id state conclusion
  run=$(latest_run_json)
  [[ -n "$run" ]] || fail 'no matching image workflow run found'
  run_id=$(jq -r '.id' <<<"$run")
  while true; do
    run=$(github_api "repos/$repository/actions/runs/$run_id")
    print_run <<<"$run" >&2
    state=$(jq -r '.status' <<<"$run")
    [[ "$state" == completed ]] && break
    sleep "$poll_seconds"
  done
  conclusion=$(jq -r '.conclusion' <<<"$run")
  [[ "$conclusion" == success ]] || fail "workflow $run_id concluded: $conclusion"
  printf '%s\n' "$run"
}

registry_token() {
  curl -fsSL "https://ghcr.io/token?scope=repository:$registry_path:pull" | \
    jq -r '.token // empty'
}

resolve_image() {
  if [[ -n ${VLLM_IMAGE:-} ]]; then
    [[ "$VLLM_IMAGE" == *@sha256:* ]] || fail 'VLLM_IMAGE must be immutable'
    printf '%s\n' "$VLLM_IMAGE"
    return
  fi
  local run head_sha token manifest digest
  run=$(wait_for_run)
  head_sha=$(jq -r '.head_sha' <<<"$run")
  token=$(registry_token)
  [[ -n "$token" ]] || fail 'GHCR did not issue an anonymous pull token'
  manifest=$(curl -fsSL \
    -H "Authorization: Bearer $token" \
    -H 'Accept: application/vnd.oci.image.index.v1+json' \
    "https://ghcr.io/v2/$registry_path/manifests/harness-$head_sha")
  digest=$(jq -r '
    [.manifests[]
      | select(.platform.os == "linux" and .platform.architecture == "amd64")
      | select((.annotations["vnd.docker.reference.type"] // "") != "attestation-manifest")
      | .digest][0] // empty' <<<"$manifest")
  [[ "$digest" =~ ^sha256:[0-9a-f]{64}$ ]] || fail 'no runnable AMD64 digest'
  printf '%s@%s\n' "$image_repo" "$digest"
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

ensure_modal_auth() { "${modal[@]}" profile current >/dev/null; }

for command in curl gh git jq uvx; do require_command "$command"; done
[[ -n "$branch" ]] || fail 'run from a branch worktree'

mode=${1:-}
case "$mode" in
  status)
    run=$(latest_run_json)
    [[ -n "$run" ]] || fail 'no matching image workflow run found'
    print_run <<<"$run"
    ;;
  wait-image) resolve_image ;;
  preflight)
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    printf 'CPU-only preflight passed: %s\n' "$image_ref"
    ;;
  stage)
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    (cd "$worktree" && VLLM_IMAGE="$image_ref" \
      "${modal[@]}" run "$script_dir/modal_app.py::stage")
    ;;
  validate)
    [[ ${VLLM_MODAL_GPU_APPROVED:-} == 1 ]] || \
      fail 'set VLLM_MODAL_GPU_APPROVED=1 only after explicit GPU approval'
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    (cd "$worktree" && VLLM_IMAGE="$image_ref" \
      "${modal[@]}" run "$script_dir/modal_app.py::main" --gpu L4)
    ;;
  get-results)
    ensure_modal_auth
    destination=${2:-${MODAL_RESULTS_DIR:-"$PWD/modal-cohere2-vision-results"}}
    mkdir -p "$destination"
    "${modal[@]}" volume get "$results_volume" / "$destination"
    printf 'Evidence downloaded to %s\n' "$destination"
    ;;
  -h|--help|help|'') usage ;;
  *) fail "unknown command: $mode" ;;
esac
