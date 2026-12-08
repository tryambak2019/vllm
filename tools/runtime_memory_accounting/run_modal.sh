#!/usr/bin/env bash

set -euo pipefail

readonly script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
readonly repo_root=$(git -C "$script_dir" rev-parse --show-toplevel)
readonly expected_branch=${EXPECTED_BRANCH:-runtime-memory-commitment-report}
readonly base_commit=${VLLM_BASE_COMMIT:-$(git -C "$repo_root" merge-base HEAD upstream/main)}
readonly candidate_commit=$(git -C "$repo_root" rev-parse HEAD)
readonly image=${MODAL_IMAGE:-}
readonly gpu=${MODAL_GPU:-RTX-PRO-6000}
readonly expected_gpu_name=${MODAL_EXPECTED_GPU_NAME:-RTX PRO 6000}
readonly expected_compute_capability=${MODAL_EXPECTED_COMPUTE_CAPABILITY:-12.0}
readonly results_volume=${MODAL_RESULTS_VOLUME:-vllm-runtime-memory-results}
readonly model_volume=${MODAL_MODEL_VOLUME:-vllm-runtime-memory-models}
readonly cache_volume=${MODAL_CACHE_VOLUME:-vllm-runtime-memory-cache}
readonly remote_source="/mnt/$(basename "$repo_root")"
readonly results_root="/mnt/$results_volume"
readonly model_root="/mnt/$model_volume"
readonly cache_root="/mnt/$cache_volume"

usage() {
  cat <<'EOF'
Usage:
  run_modal.sh check
  run_modal.sh init
  run_modal.sh verify-image
  run_modal.sh probe
  run_modal.sh shell
  run_modal.sh run-baseline -- COMMAND [ARG ...]
  run_modal.sh run-candidate -- COMMAND [ARG ...]
  run_modal.sh get-results [LOCAL_DIRECTORY]

`check`, `init`, `verify-image`, and `get-results` do not allocate a GPU.
`verify-image` does allocate a CPU-only Modal container. Every other mode
requires MODAL_GPU_AUTHORIZATION=approved-by-user and incurs Modal GPU charges.

Required for GPU modes:
  MODAL_IMAGE=ghcr.io/OWNER/vllm-runtime-memory-validation@sha256:DIGEST

Optional:
  MODAL_GPU=RTX-PRO-6000
  MODAL_EXPECTED_GPU_NAME='RTX PRO 6000'
  MODAL_EXPECTED_COMPUTE_CAPABILITY=12.0
  RUNTIME_MEMORY_CACHE_MODE=cold|warm
  RUNTIME_MEMORY_CACHE_KEY=NAME  # required for warm cache reuse
EOF
}

fail() {
  printf 'Error: %s\n' "$1" >&2
  exit 1
}

validate_configuration() {
  [[ $(basename "$repo_root") =~ ^[A-Za-z0-9._-]+$ ]] ||
    fail 'worktree directory name contains unsupported characters'
  [[ $expected_gpu_name =~ ^[A-Za-z0-9._\ -]+$ ]] ||
    fail 'MODAL_EXPECTED_GPU_NAME contains unsupported characters'
  [[ $expected_compute_capability =~ ^[0-9]+\.[0-9]+$ ]] ||
    fail 'MODAL_EXPECTED_COMPUTE_CAPABILITY must look like 8.9'
  local volume
  for volume in "$results_volume" "$model_volume" "$cache_volume"; do
    [[ $volume =~ ^[A-Za-z0-9._-]+$ ]] ||
      fail "Modal volume name contains unsupported characters: $volume"
  done
}

validate_worktree() {
  validate_configuration
  [[ $(git -C "$repo_root" branch --show-current) == "$expected_branch" ]] ||
    fail "worktree must be on $expected_branch"
  [[ -z $(git -C "$repo_root" status --short) ]] ||
    fail 'worktree must be clean so the candidate is reproducible'

  local path
  while IFS= read -r path; do
    case "$path" in
      vllm/*.py | tests/*.py | docs/* | \
        tools/runtime_memory_accounting/* | \
        .github/workflows/runtime-memory-validation-image.yml)
        ;;
      *)
        fail "candidate change requires a full image instead of a Python overlay: $path"
        ;;
    esac
  done < <(git -C "$repo_root" diff --name-only "$base_commit...$candidate_commit")
}

validate_image() {
  [[ -n "$image" ]] || fail 'MODAL_IMAGE is required for remote image modes'
  [[ $image =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$ ]] ||
    fail 'MODAL_IMAGE must be a digest-pinned lowercase GHCR reference'
}

require_gpu_authorization() {
  [[ ${MODAL_GPU_AUTHORIZATION:-} == approved-by-user ]] || fail \
    'GPU mode blocked; explicit user approval and MODAL_GPU_AUTHORIZATION=approved-by-user are required'
}

command -v uvx >/dev/null || fail 'uvx is required'
modal=(uvx --from modal modal)

ensure_auth() {
  "${modal[@]}" token info >/dev/null
}

ensure_volume() {
  local volume=$1
  if ! "${modal[@]}" volume ls "$volume" / >/dev/null 2>&1; then
    "${modal[@]}" volume create --version=2 "$volume"
  fi
}

ensure_volumes() {
  ensure_volume "$results_volume"
  ensure_volume "$model_volume"
  ensure_volume "$cache_volume"
}

read -r -d '' remote_image_gate <<EOF || true
set -euo pipefail
source /opt/vllm-runtime-memory/image.env
[[ "\$VLLM_BUILD_COMMIT" == '$base_commit' ]] || {
  printf 'Image commit %s does not match baseline $base_commit.\n' \
    "\$VLLM_BUILD_COMMIT" >&2
  exit 1
}
python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("vllm")
if spec is None or spec.origin is None:
    raise SystemExit("vllm is not installed")
package = Path(spec.origin).resolve().parent
if "site-packages" not in package.parts:
    raise SystemExit(f"baseline vllm is not the installed wheel: {package}")
print(f"Baseline package: {package}")
PY
EOF

read -r -d '' remote_gpu_gate <<EOF || true
gpu_name=\$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
gpu_cc=\$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1p')
gpu_count=\$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
[[ "\$gpu_count" -eq 1 ]] || {
  printf 'Expected one GPU, received %s.\n' "\$gpu_count" >&2
  exit 1
}
[[ "\$gpu_name" == *'$expected_gpu_name'* ]] || {
  printf 'Expected GPU containing %s, received %s.\n' \
    '$expected_gpu_name' "\$gpu_name" >&2
  exit 1
}
[[ "\$gpu_cc" == '$expected_compute_capability' ]] || {
  printf 'Expected compute capability %s, received %s.\n' \
    '$expected_compute_capability' "\$gpu_cc" >&2
  exit 1
}
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit \
  --format=csv
EOF

readonly remote_gate="$remote_image_gate
$remote_gpu_gate"

make_run_setup() {
  local arm=$1
  local cache_mode=${RUNTIME_MEMORY_CACHE_MODE:-cold}
  local cache_key run_id
  run_id="${candidate_commit:0:12}-$(date -u +%Y%m%dT%H%M%SZ)-$$-$arm"
  case "$cache_mode" in
    cold)
      cache_key="cold/$run_id"
      ;;
    warm)
      [[ -n ${RUNTIME_MEMORY_CACHE_KEY:-} ]] ||
        fail 'RUNTIME_MEMORY_CACHE_KEY is required when cache mode is warm'
      [[ $RUNTIME_MEMORY_CACHE_KEY =~ ^[A-Za-z0-9._-]+$ ]] ||
        fail 'RUNTIME_MEMORY_CACHE_KEY contains unsupported characters'
      cache_key="warm/$RUNTIME_MEMORY_CACHE_KEY"
      ;;
    *)
      fail 'RUNTIME_MEMORY_CACHE_MODE must be cold or warm'
      ;;
  esac

  cat <<EOF
export HF_HOME='$model_root/huggingface'
export VLLM_CACHE_ROOT='$cache_root/$cache_key/$arm/vllm'
export TORCHINDUCTOR_CACHE_DIR='$cache_root/$cache_key/$arm/inductor'
export TRITON_CACHE_DIR='$cache_root/$cache_key/$arm/triton'
export FLASHINFER_CACHE_DIR='$cache_root/$cache_key/$arm/flashinfer'
export VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR='$cache_root/$cache_key/$arm/flashinfer-autotune'
export RESULTS_DIR='$results_root/$run_id'
mkdir -p "\$HF_HOME" "\$VLLM_CACHE_ROOT" "\$TORCHINDUCTOR_CACHE_DIR" \
  "\$TRITON_CACHE_DIR" "\$FLASHINFER_CACHE_DIR" \
  "\$VLLM_FLASHINFER_AUTOTUNE_CACHE_DIR" "\$RESULTS_DIR"
{
  printf 'arm=%s\n' '$arm'
  printf 'baseline_commit=%s\n' '$base_commit'
  printf 'candidate_commit=%s\n' '$candidate_commit'
  printf 'cache_mode=%s\n' '$cache_mode'
  printf 'cache_key=%s\n' '$cache_key'
  cat /opt/vllm-runtime-memory/image.env
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total,power.limit \
    --format=csv
} > "\$RESULTS_DIR/manifest.txt"
EOF
}

shell_options=(
  shell
  --gpu "$gpu"
  --image "$image"
  --cpu 16
  --memory 65536
  --volume "$results_volume"
  --volume "$model_volume"
  --volume "$cache_volume"
  --add-local "$repo_root"
)
cpu_shell_options=(
  shell
  --image "$image"
  --cpu 2
  --memory 4096
)
if [[ -n ${MODAL_REGION:-} ]]; then
  shell_options+=(--region "$MODAL_REGION")
  cpu_shell_options+=(--region "$MODAL_REGION")
fi

run_remote() {
  local pty_flag=$1
  local program=$2
  local encoded_program
  encoded_program=$(printf '%s' "$program" | base64 | tr -d '\n')
  "${modal[@]}" "${shell_options[@]}" "$pty_flag" \
    --cmd "printf %s $encoded_program | base64 -d | bash"
}

run_cpu_remote() {
  local program=$1
  local encoded_program
  encoded_program=$(printf '%s' "$program" | base64 | tr -d '\n')
  "${modal[@]}" "${cpu_shell_options[@]}" --no-pty \
    --cmd "printf %s $encoded_program | base64 -d | bash"
}

run_command() {
  local arm=$1
  shift
  [[ ${1:-} == -- ]] && shift
  [[ $# -gt 0 ]] || fail "run-$arm requires a command"
  local setup command_string
  setup=$(make_run_setup "$arm")
  printf -v command_string '%q ' "$@"
  if [[ $arm == candidate ]]; then
    setup+=$'\n'"overlay_root=\$(/opt/vllm-runtime-memory/prepare_python_overlay.sh '$remote_source')"
    setup+=$'\n'"export PYTHONPATH=\"\$overlay_root\${PYTHONPATH:+:\$PYTHONPATH}\""
    setup+=$'\n'"python3 -c 'import vllm; print(\"Candidate package:\", vllm.__file__)'"
  fi
  run_remote --no-pty \
    "$remote_gate"$'\n'"$setup"$'\ntrap "sync" EXIT\n'"$command_string"
}

mode=${1:-}
case "$mode" in
  check)
    [[ $# -eq 1 ]] || fail 'check takes no arguments'
    validate_worktree
    printf 'Branch: %s\nBaseline: %s\nCandidate: %s\n' \
      "$expected_branch" "$base_commit" "$candidate_commit"
    if [[ -n "$image" ]]; then
      validate_image
      printf 'Image: %s\n' "$image"
    fi
    printf 'Local checks passed; no Modal resource was allocated.\n'
    ;;
  init)
    [[ $# -eq 1 ]] || fail 'init takes no arguments'
    validate_worktree
    ensure_auth
    ensure_volumes
    printf 'Modal authentication and persistent volumes are ready; no GPU was allocated.\n'
    ;;
  verify-image)
    [[ $# -eq 1 ]] || fail 'verify-image takes no arguments'
    validate_worktree
    validate_image
    ensure_auth
    run_cpu_remote "$remote_image_gate"
    printf 'Image identity passed in a CPU-only Modal container; no GPU was allocated.\n'
    ;;
  probe)
    [[ $# -eq 1 ]] || fail 'probe takes no arguments'
    validate_worktree
    validate_image
    require_gpu_authorization
    ensure_auth
    ensure_volumes
    run_remote --no-pty "$remote_gate"$'\nsync\n'
    ;;
  shell)
    [[ $# -eq 1 ]] || fail 'shell takes no arguments'
    validate_worktree
    validate_image
    require_gpu_authorization
    ensure_auth
    ensure_volumes
    run_remote --pty "$remote_gate"$'\ntrap "sync" EXIT\nexec bash -il\n'
    ;;
  run-baseline | run-candidate)
    validate_worktree
    validate_image
    require_gpu_authorization
    ensure_auth
    ensure_volumes
    run_command "${mode#run-}" "${@:2}"
    ;;
  get-results)
    [[ $# -le 2 ]] || fail 'get-results accepts at most one destination'
    ensure_auth
    destination=${2:-"$PWD/modal-runtime-memory-results"}
    "${modal[@]}" volume get "$results_volume" / "$destination"
    ;;
  -h | --help | '')
    usage
    ;;
  *)
    usage >&2
    fail "unknown mode: $mode"
    ;;
esac
