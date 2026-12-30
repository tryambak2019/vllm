#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
mode=${1:-help}
shift || true
gpu_type=l40s
suite=reference-ppl
lock=${VLLM_RUNPOD_IMAGE_LOCK:-"$root/runpod-images.json"}
image=''
source_commit=''
pod_id=''

usage() {
  cat <<'EOF'
Usage: run-runpod.sh plan|preflight|execute|status|delete [OPTIONS]
  --gpu-type a100|a40|l40|l40s  default l40s
  --suite ppl|reference-ppl|content-hw|ci  default reference-ppl
  --pod-id ID  required by delete

execute requires VLLM_RUNPOD_GPU_APPROVED=1. It creates one Secure Cloud
Pod, stages pinned inputs, runs the suite, fetches results, and deletes the
Pod. No network or volume is retained. plan, preflight, and status are read-only.
EOF
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }
while (($#)); do
  (($# >= 2)) || fail "missing value for $1"
  case $1 in
    --gpu-type) gpu_type=$2 ;;
    --suite) suite=$2 ;;
    --pod-id) pod_id=$2 ;;
    *) fail "unknown option: $1" ;;
  esac
  shift 2
done
[[ $mode == help || $mode == -h || $mode == --help ]] && { usage; exit 0; }
case $gpu_type in
  a100) gpu_id='NVIDIA A100-SXM4-80GB'; gpu_name=A100; arch=8.0 ;;
  a40) gpu_id='NVIDIA A40'; gpu_name=A40; arch=8.6 ;;
  l40) gpu_id='NVIDIA L40'; gpu_name=L40; arch=8.9 ;;
  l40s) gpu_id='NVIDIA L40S'; gpu_name=L40S; arch=8.9 ;;
  *) fail 'gpu type must be a100, a40, l40, or l40s' ;;
esac
[[ $suite == ppl || $suite == reference-ppl || $suite == content-hw ||
   $suite == ci ]] ||
  fail 'invalid suite'
for tool in runpodctl jq git ssh scp shasum; do
  command -v "$tool" >/dev/null || fail "$tool is required"
done
if [[ -f $lock ]]; then
  entry=$(jq -er --arg arch "$arch" '.images[$arch] // empty' "$lock") ||
    fail "image lock lacks architecture $arch"
  image=$(jq -er '.image' <<< "$entry")
  source_commit=$(jq -er '.source_commit' <<< "$entry")
  [[ $(jq -er '.cuda_architecture' <<< "$entry") == "$arch" ]] ||
    fail 'image lock architecture mismatch'
fi

catalog() {
  runpodctl gpu list --include-unavailable | jq -er --arg id "$gpu_id" \
    '[.[] | select(.gpuId == $id)][0] // empty'
}

verify_results() {
  local manifest rows file digest bytes count=0
  for manifest in "$results"/*/manifest.json; do
    [[ -f $manifest ]] || continue
    ((count += 1))
    rows=$(jq -er 'to_entries[] | [.key, .value.sha256, .value.bytes] | @tsv' \
      "$manifest") || return 1
    while IFS=$'\t' read -r file digest bytes; do
      [[ -n $file && $file != */* && $file != .* ]] || return 1
      [[ -f ${manifest%/*}/$file ]] || return 1
      [[ $(shasum -a 256 "${manifest%/*}/$file" | cut -d' ' -f1) == "$digest" ]] ||
        return 1
      [[ $(wc -c < "${manifest%/*}/$file" | tr -d ' ') == "$bytes" ]] ||
        return 1
    done <<< "$rows"
  done
  ((count >= $1))
}

preflight() {
  local item worktree
  [[ $image =~ ^ghcr\.io/[A-Za-z0-9._-]+/vllm-nemotron-parse35-runpod@sha256:[0-9a-f]{64}$ ]] ||
    fail 'use a reviewed immutable Runpod GHCR image digest'
  [[ $source_commit =~ ^[0-9a-f]{40}$ ]] || fail 'set a full runtime source commit'
  worktree=$(git -C "$root" rev-parse --show-toplevel)
  git -C "$worktree" cat-file -e "$source_commit^{commit}" ||
    fail 'runtime source commit is unavailable locally'
  git -C "$worktree" merge-base --is-ancestor "$source_commit" HEAD ||
    fail 'runtime source commit must be an ancestor of this branch'
  git -C "$worktree" diff --quiet "$source_commit" HEAD -- \
    CMakeLists.txt cmake csrc docker/Dockerfile pyproject.toml requirements \
    rust setup.py tests/models/multimodal/generation/test_nemotron_parse_35.py \
    tools vllm || fail 'runtime source changed; rebuild and review the image'
  [[ -z $(git -C "$worktree" status --porcelain -- \
    validation/nemotron_parse35/ ':!validation/nemotron_parse35/runpod-images.json') ]] ||
    fail 'uncommitted harness changes require review'
  [[ -s $HOME/.runpod/ssh/runpodctl-ssh-key ]] || fail 'Runpod SSH key is missing'
  runpodctl doctor | jq -e '.healthy == true' >/dev/null ||
    fail 'Runpod CLI or SSH key is not healthy'
  item=$(catalog) || fail 'GPU type is absent from Runpod catalog'
  jq -e '.secureCloud == true and .memoryInGb >= 48 and .available == true' \
    <<< "$item" >/dev/null || fail "$gpu_type has no available Secure Cloud stock"
  printf 'gpu=%s architecture=%s image=%s\n' "$gpu_id" "$arch" "$image"
  printf 'availability and host CUDA version can change before allocation\n'
}

case $mode in
  plan)
    catalog | jq -r --arg arch "$arch" \
      '"gpu=\(.gpuId) arch=\($arch) available=\(.available) secure_usd_per_hour=\(.securePricePerHr) stock=\(.stockStatus)"'
    printf 'image=%s source=%s suite=%s\n' \
      "${image:-UNCONFIGURED}" "${source_commit:-UNCONFIGURED}" "$suite"
    ;;
  preflight) preflight ;;
  status)
    runpodctl pod list | jq -r '.[] | select(.name | startswith("parse35-")) |
      "id=\(.id) name=\(.name) status=\(.status // .runtimeStatus)"'
    ;;
  delete)
    [[ $pod_id =~ ^[A-Za-z0-9_-]+$ ]] || fail 'set a valid --pod-id'
    pod=$(runpodctl pod get "$pod_id") || fail 'Pod was not found'
    jq -e '.name | startswith("parse35-")' <<< "$pod" >/dev/null ||
      fail 'refusing to delete a Pod outside this harness'
    runpodctl pod delete "$pod_id"
    ;;
  execute)
    [[ ${VLLM_RUNPOD_GPU_APPROVED:-} == 1 ]] ||
      fail 'GPU action requires explicit approval and VLLM_RUNPOD_GPU_APPROVED=1'
    preflight
    name="parse35-$(date -u +%m%d%H%M%S)-$RANDOM"
    results=${VLLM_RUNPOD_RESULTS_DIR:-"$(git -C "$root" rev-parse --show-toplevel)/../runpod-parse35-results"}
    mkdir -p "$results/$name"
    results="$results/$name"
    phase=create
    ssh_options=()
    cleanup() {
      local status=$? ids id
      trap - EXIT INT TERM
      if [[ -n $pod_id ]]; then
        runpodctl pod logs "$pod_id" --tail 500 > "$results/pod-logs.jsonl" 2>/dev/null || true
        if [[ -n ${host:-} && -n ${port:-} ]] && ((${#ssh_options[@]})); then
          scp "${ssh_options[@]}" -P "$port" -r \
            "root@$host:/results/." "$results/" || status=1
          if ((status == 0)); then
            verify_results 2 || status=1
          else
            verify_results 1 || status=1
          fi
        fi
      fi
      ids=$(runpodctl pod list | jq -r --arg name "$name" \
        '.[] | select(.name == $name) | .id') || { echo 'Pod lookup failed' >&2; exit 1; }
      while IFS= read -r id; do
        [[ -n $id ]] || continue
        runpodctl pod delete "$id" || { echo "Delete Pod $id manually" >&2; status=1; }
      done <<< "$ids"
      ids=$(runpodctl pod list | jq -r --arg name "$name" \
        '.[] | select(.name == $name) | .id') || status=1
      [[ -z $ids ]] || { echo "Pod remains: $ids" >&2; status=1; }
      jq -n --arg state "$( ((status)) && echo error || echo pass )" \
        --arg phase "$phase" --arg pod_id "$pod_id" --arg gpu "$gpu_id" \
        --arg arch "$arch" --arg image "$image" --arg suite "$suite" \
        '{status:$state, phase:$phase, pod_id:$pod_id, gpu:$gpu,
          cuda_architecture:$arch, image:$image, suite:$suite}' \
        > "$results/control-summary.json"
      if ((status)); then
        jq -n --arg phase "$phase" --arg pod_id "$pod_id" \
          '{status:"error", phase:$phase, pod_id:$pod_id,
            next_checks:["inspect private Pod system and container logs",
              "inspect private SSH stage and run logs",
              "inspect guest RCA and artifact manifests if fetched",
              "verify the Pod was deleted"]}' > "$results/control-rca.json"
      fi
      exit "$status"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    created=$(runpodctl pod create --name "$name" --gpu-id "$gpu_id" \
      --gpu-count 1 --cloud-type SECURE --image "$image" \
      --container-disk-in-gb 200 --ports 22/tcp --min-cuda-version 13.2)
    pod_id=$(jq -er '.id' <<< "$created") || fail 'Pod create returned no ID'
    printf 'pod_id=%s\n' "$pod_id"
    phase=wait_ssh_endpoint
    for attempt in {1..60}; do
      pod=$(runpodctl pod get "$pod_id") || fail 'Pod disappeared during startup'
      [[ $(jq -r '.status // .runtimeStatus' <<< "$pod") != ERROR ]] ||
        fail 'Pod entered an error state; inspect private system logs'
      host=$(jq -r '.ssh.direct.host // empty' <<< "$pod")
      port=$(jq -r '.ssh.direct.port // empty' <<< "$pod")
      [[ -n $host && $port =~ ^[0-9]+$ ]] && break
      ((attempt < 60)) || fail 'no direct SSH endpoint after 10 minutes'
      sleep 10
    done
    ssh_options=(-i "$HOME/.runpod/ssh/runpodctl-ssh-key" -o IdentitiesOnly=yes
      -o BatchMode=yes -o StrictHostKeyChecking=accept-new
      -o UserKnownHostsFile="$results/known_hosts" -o ConnectTimeout=15)
    phase=wait_ssh
    for attempt in {1..30}; do
      if ssh "${ssh_options[@]}" -p "$port" "root@$host" true >/dev/null 2>&1; then
        break
      fi
      ((attempt < 30)) || fail 'SSH did not become ready after five minutes'
      sleep 10
    done
    ssh "${ssh_options[@]}" -p "$port" "root@$host" \
      'mkdir -p /opt/nemotron-parse35 /models /dataset /results'
    phase=copy_harness
    scp "${ssh_options[@]}" -P "$port" \
      "$root/gcp_guest.py" "$root/ppl_worker.py" "$root/hf_ppl_worker.py" \
      "$root/stage_inputs.py" "$root/download_inputs.py" "$root/ci_inputs.py" \
      "root@$host:/opt/nemotron-parse35/"
    harness_hash=$(tar -C "$root" -cf - gcp_guest.py ppl_worker.py \
      hf_ppl_worker.py stage_inputs.py download_inputs.py ci_inputs.py |
      shasum -a 256 | cut -d' ' -f1)
    command_prefix='env -u RUNPOD_API_KEY -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN HF_HOME=/models/hf-cache VLLM_ASSETS_CACHE=/dataset/assets VLLM_TEST_NEMOTRON_PARSE35_MODEL=/models/nemotron-3.5-parse'
    phase=stage
    ssh "${ssh_options[@]}" -p "$port" "root@$host" \
      "timeout -k 10s 180m $command_prefix python /opt/nemotron-parse35/gcp_guest.py stage --suite '$suite' --image '$image' --source-commit '$source_commit' --harness-sha256 '$harness_hash'" \
      > "$results/stage-ssh.log" 2>&1
    phase=run
    ssh "${ssh_options[@]}" -p "$port" "root@$host" \
      "timeout -k 10s 180m $command_prefix python /opt/nemotron-parse35/gcp_guest.py run --suite '$suite' --gpu-name '$gpu_name' --cuda-arch '$arch' --image '$image' --source-commit '$source_commit' --harness-sha256 '$harness_hash'" \
      > "$results/run-ssh.log" 2>&1
    ;;
  *) fail "unknown mode: $mode" ;;
esac
