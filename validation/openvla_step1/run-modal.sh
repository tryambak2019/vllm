#!/usr/bin/env bash
# Resolve the GitHub image and drive the bounded OpenVLA Step 1 Modal run.

set -euo pipefail

readonly default_worktree='/Users/happyuser/Desktop/work/vllm-issue-72871-openvla'
readonly expected_branch='issue-72871-openvla-device-normalize'
readonly github_repo='tryambak2019/vllm'
readonly workflow_file='openvla-step1-image.yml'
readonly image_repo='ghcr.io/tryambak2019/vllm-openvla-step1'
readonly registry_path='tryambak2019/vllm-openvla-step1'
readonly results_volume='vllm-openvla-step1-results'

worktree=${VLLM_OPENVLA_WORKTREE:-$default_worktree}
modal_app="$worktree/validation/openvla_step1/modal_app.py"
poll_seconds=${GITHUB_POLL_SECONDS:-15}
modal=(uvx --from modal==1.7.1 --with regex==2026.2.28 modal)

usage() {
  cat <<'EOF'
Usage: run-modal.sh {status|wait-image|preflight|stage|validate|all|get-results}

  status       Show the latest image workflow run.
  wait-image   Wait for success and print the immutable AMD64 image.
  preflight    Check GitHub, public GHCR pull, and Modal auth (no GPU).
  stage        Download pinned model and dataset to Modal Volumes (no GPU).
  validate     Run the vLLM/HF comparison sequentially on one L40S.
  all          Wait, stage, validate, and retrieve evidence even on failure.
  get-results  Download the persistent results volume (no GPU).

GPU commands require VLLM_MODAL_GPU_APPROVED=1. Only L40S is accepted.
VLLM_IMAGE may override image lookup, but must contain @sha256:.
MODAL_RESULTS_DIR controls the local evidence destination.
EOF
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }
require_command() { command -v "$1" >/dev/null || fail "$1 is required"; }

check_local_state() {
  [[ -d "$worktree" ]] || fail "missing worktree: $worktree"
  [[ $(git -C "$worktree" branch --show-current) == "$expected_branch" ]] || \
    fail "worktree is not on $expected_branch"
  [[ -f "$modal_app" ]] || fail "missing Modal app: $modal_app"
}

github_api() {
  gh api -H 'Accept: application/vnd.github+json' \
    -H 'X-GitHub-Api-Version: 2022-11-28' "$1"
}

latest_run_json() {
  if [[ -n ${GITHUB_RUN_ID:-} ]]; then
    github_api "https://api.github.com/repos/$github_repo/actions/runs/$GITHUB_RUN_ID"
    return
  fi
  github_api \
    "https://api.github.com/repos/$github_repo/actions/workflows/$workflow_file/runs?branch=$expected_branch&per_page=20" | \
    jq -c --arg branch "$expected_branch" \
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
    run=$(github_api "https://api.github.com/repos/$github_repo/actions/runs/$run_id")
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
    "https://ghcr.io/v2/$registry_path/manifests/sha-$head_sha")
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

stage_inputs() {
  local image_ref=$1
  (cd "$worktree" && VLLM_IMAGE="$image_ref" \
    "${modal[@]}" run "$modal_app::stage")
}

run_validation() {
  local image_ref=$1
  [[ ${VLLM_MODAL_GPU_APPROVED:-} == 1 ]] || \
    fail 'set VLLM_MODAL_GPU_APPROVED=1 after explicit GPU approval'
  (cd "$worktree" && VLLM_IMAGE="$image_ref" \
    "${modal[@]}" run "$modal_app::main" --gpu L40S)
}

download_results() {
  local destination=$1
  mkdir -p "$destination"
  "${modal[@]}" volume get "$results_volume" / "$destination"
  printf 'Evidence downloaded to %s\n' "$destination"
}

for command in curl gh git jq uvx; do require_command "$command"; done
check_local_state

mode=${1:-}
case "$mode" in
  status)
    [[ $# -eq 1 ]] || fail 'status takes no arguments'
    run=$(latest_run_json)
    [[ -n "$run" ]] || fail 'no matching image workflow run found'
    print_run <<<"$run"
    ;;
  wait-image)
    [[ $# -eq 1 ]] || fail 'wait-image takes no arguments'
    resolve_image
    ;;
  preflight)
    [[ $# -eq 1 ]] || fail 'preflight takes no arguments'
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    printf 'CPU-only preflight passed: %s\n' "$image_ref"
    ;;
  stage)
    [[ $# -eq 1 ]] || fail 'stage takes no arguments'
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    stage_inputs "$image_ref"
    ;;
  validate)
    [[ $# -eq 1 ]] || fail 'validate takes no arguments'
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    run_validation "$image_ref"
    ;;
  all)
    [[ $# -eq 1 ]] || fail 'all takes no arguments'
    ensure_modal_auth
    image_ref=$(resolve_image)
    verify_public_image "$image_ref"
    stage_inputs "$image_ref"
    validation_status=0
    run_validation "$image_ref" || validation_status=$?
    destination=${MODAL_RESULTS_DIR:-"$PWD/modal-openvla-step1-results"}
    download_results "$destination"
    exit "$validation_status"
    ;;
  get-results)
    [[ $# -le 2 ]] || fail 'get-results accepts one destination'
    ensure_modal_auth
    download_results "${2:-${MODAL_RESULTS_DIR:-$PWD/modal-openvla-step1-results}}"
    ;;
  -h|--help|help|'') usage ;;
  *) fail "unknown command: $mode" ;;
esac
