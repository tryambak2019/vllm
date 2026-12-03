#!/usr/bin/env bash
# Run the prebuilt PR #67794 cutoff benchmark on Modal.

set -euo pipefail

readonly repo_root=$(git rev-parse --show-toplevel)
readonly expected_branch=pr-67794
readonly pr_head=f56fb3cd6691398bd0520d02fe1b51fad068d1c2
readonly gpu=RTX-PRO-6000
readonly volume=vllm-pr-67794-results
readonly image=${MODAL_IMAGE:?Set MODAL_IMAGE to the immutable GHCR image tag.}
readonly run_id="cutoff-prebuilt-$(date -u +%Y%m%dT%H%M%SZ)"
readonly artifact_root="$repo_root/.artifacts/$run_id"

[[ "$repo_root" == /Users/happyuser/Desktop/vllm-pr-67794 ]] || {
  printf 'Run this only from the PR #67794 worktree.\n' >&2
  exit 1
}
[[ $(git branch --show-current) == "$expected_branch" ]] || {
  printf 'Expected branch %s.\n' "$expected_branch" >&2
  exit 1
}
git merge-base --is-ancestor "$pr_head" HEAD

modal=(uvx --from modal modal)
"${modal[@]}" token info >/dev/null
if ! "${modal[@]}" volume ls "$volume" / >/dev/null 2>&1; then
  "${modal[@]}" volume create --version=2 "$volume"
fi

read -r -d '' remote_program <<'EOF' || true
set -euo pipefail
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')
gpu_cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sed -n '1p')
power_values=$(nvidia-smi \
  --query-gpu=power.limit,power.default_limit \
  --format=csv,noheader,nounits | sed -n '1p')
power_limit=$(printf '%s\n' "$power_values" | awk -F, \
  '{gsub(/ /, "", $1); print $1}')
default_power_limit=$(printf '%s\n' "$power_values" | awk -F, \
  '{gsub(/ /, "", $2); print $2}')

[[ "$gpu_name" == *'RTX PRO 6000'* ]]
[[ "$gpu_cc" == '12.0' ]]
awk -v enforced="$power_limit" -v default_limit="$default_power_limit" \
  'BEGIN { exit !(enforced + 1 >= default_limit) }'

export RESULTS_DIR=/mnt/vllm-pr-67794-results
cd /workspace/vllm
/opt/bench/run_prebuilt_cutoff.sh
sync
EOF
remote_program="export RESULT_RUN_ID='$run_id'"$'\n'"$remote_program"

encoded_program=$(printf '%s' "$remote_program" | base64 | tr -d '\n')
"${modal[@]}" shell \
  --gpu "$gpu" \
  --image "$image" \
  --cpu 16 \
  --memory 65536 \
  --volume "$volume" \
  --no-pty \
  --cmd "printf %s $encoded_program | base64 -d | bash"

mkdir -p "$artifact_root"
"${modal[@]}" volume get "$volume" "/$run_id" "$artifact_root"
for result in fused-a reconstruct fused-b cost; do
  [[ -n $(find "$artifact_root" -name "$result.json" -type f -size +0c \
    -print -quit) ]] || {
    printf 'Missing result artifact: %s.json\n' "$result" >&2
    exit 1
  }
done
printf 'Downloaded verified result set to %s\n' "$artifact_root"
