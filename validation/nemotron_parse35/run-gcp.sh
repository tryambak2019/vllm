#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=''
region=us-central1
zone=''
gpu_type=rtx-pro-6000
instance=parse35-ppl-spot
suite=reference-ppl
subnet=default
ssh_cidr=${GCP_SSH_CIDR:-}
mode=${1:-help}
shift || true

usage() {
  cat <<'EOF'
Usage: run-gcp.sh MODE --project PROJECT [OPTIONS]

Modes: plan, quota, preflight, execute
Options:
  --region REGION              default us-central1
  --zone ZONE                  default REGION-b (verify availability)
  --gpu-type rtx-pro-6000|a100-80gb  default rtx-pro-6000
  --instance PREFIX            default parse35-ppl-spot
  --suite ppl|reference-ppl|content-hw  default reference-ppl
  --subnet SUBNET              default default
  --ssh-cidr IPv4/32           operator public IPv4; or set GCP_SSH_CIDR

execute creates temporary firewall rules and one public-IP Spot VM, stages
inputs, runs the selected suite, fetches results, and deletes the VM and rules.
It requires VLLM_GCP_GPU_APPROVED=1; plan, quota, and preflight do not.
EOF
}

fail() { printf 'Error: %s\n' "$1" >&2; exit 1; }
while (($#)); do
  (($# >= 2)) || fail "missing value for $1"
  case "$1" in
    --project) project=$2 ;; --region) region=$2 ;; --zone) zone=$2 ;;
    --gpu-type) gpu_type=$2 ;; --instance) instance=$2 ;;
    --suite) suite=$2 ;; --subnet) subnet=$2 ;;
    --ssh-cidr) ssh_cidr=$2 ;;
    *) fail "unknown option: $1" ;;
  esac
  shift 2
done
[[ $mode == help || $mode == -h || $mode == --help ]] && { usage; exit 0; }
[[ $project =~ ^[a-z][a-z0-9-]{4,61}[a-z0-9]$ ]] || fail 'invalid project ID'
[[ $region =~ ^[a-z]+(-[a-z]+)*[0-9]+$ ]] || fail 'invalid region'
[[ $instance =~ ^[a-z]([-a-z0-9]*[a-z0-9])?$ ]] || fail 'invalid VM name'
[[ $subnet =~ ^[a-z]([-a-z0-9]*[a-z0-9])?$ ]] || fail 'invalid subnet name'
case $gpu_type in
  rtx-pro-6000)
    machine=g4-standard-48; disk=hyperdisk-balanced
    gpu_name='RTX PRO 6000'; required_arch=12.0
    quota_id=PREEMPTIBLE-NVIDIA-RTX-PRO-6000-GPUS-per-project-region ;;
  a100-80gb)
    machine=a2-ultragpu-1g; disk=pd-balanced
    gpu_name=A100; required_arch=8.0
    quota_id=PREEMPTIBLE-NVIDIA-A100-80GB-GPUS-per-project-region ;;
  *) fail 'gpu type must be rtx-pro-6000 or a100-80gb' ;;
esac
if [[ -z $zone ]]; then
  zone=${region}-b
  if [[ $region == us-central1 && $gpu_type == a100-80gb ]]; then
    zone=us-central1-c
  fi
fi
[[ $zone == "$region"-[a-z] ]] || fail 'zone must belong to region'
[[ $suite == ppl || $suite == reference-ppl || $suite == content-hw ]] || fail 'invalid suite'
command -v gcloud >/dev/null || fail 'gcloud CLI is required'
command -v jq >/dev/null || fail 'jq is required'
gcloud_args=(--project="$project" --quiet)
vm_args=("$instance" --zone="$zone" "${gcloud_args[@]}")
image_family=common-cu129-ubuntu-2204-nvidia-580
lock="$root/gcp-runtime-image.json"
image=${VLLM_GCP_IMAGE:-}
source_commit=${VLLM_GCP_RUNTIME_SOURCE_COMMIT:-}
image_arch=${VLLM_GCP_CUDA_ARCHITECTURE:-}
if [[ -f $lock && -z $image && -z $source_commit && -z $image_arch ]]; then
  image=$(jq -er '.image' "$lock")
  source_commit=$(jq -er '.source_commit' "$lock")
  image_arch=$(jq -er '.cuda_architecture' "$lock")
fi
harness_hash=$(tar -C "$root" -cf - run-gcp.sh gcp_guest.py gcp_vm.sh ppl_worker.py \
  hf_ppl_worker.py stage_inputs.py download_inputs.py | shasum -a 256 | cut -d' ' -f1)

approval() {
  [[ ${VLLM_GCP_GPU_APPROVED:-} == 1 ]] ||
    fail 'GPU action requires fresh explicit approval and VLLM_GCP_GPU_APPROVED=1'
}

runtime_source() {
  local worktree
  [[ $image =~ @sha256:[0-9a-f]{64}$ && $source_commit =~ ^[0-9a-f]{40}$ ]] ||
    fail 'set an immutable GCP image and full runtime source commit'
  [[ $image_arch == "$required_arch" ]] ||
    fail "image architecture must be $required_arch for $gpu_type"
  worktree=$(git -C "$root" rev-parse --show-toplevel)
  git -C "$worktree" cat-file -e "$source_commit^{commit}" ||
    fail 'locked runtime source commit is unavailable'
  git -C "$worktree" merge-base --is-ancestor "$source_commit" HEAD ||
    fail 'image source must be an ancestor of the harness branch'
  git -C "$worktree" diff --quiet "$source_commit" HEAD -- \
    CMakeLists.txt cmake csrc docker/Dockerfile pyproject.toml requirements \
    rust setup.py tests/models/multimodal/generation/test_nemotron_parse_35.py \
    tools vllm || fail 'locked image predates runtime changes; rebuild and update lock'
  git -C "$worktree" diff --quiet -- vllm tests/models/multimodal/generation/ ||
    fail 'uncommitted runtime changes require a new immutable image'
  git -C "$worktree" diff --cached --quiet -- vllm tests/models/multimodal/generation/ ||
    fail 'staged runtime changes require a new immutable image'
  git -C "$worktree" diff --quiet -- validation/nemotron_parse35/ ||
    fail 'uncommitted GCP harness changes require review'
  git -C "$worktree" diff --cached --quiet -- validation/nemotron_parse35/ ||
    fail 'staged GCP harness changes require review'
}

remote() { gcloud compute ssh "${vm_args[@]}" --command="$1"; }

fetch_results() {
  local destination
  destination=${GCP_RESULTS_DIR:-"$(git -C "$root" rev-parse --show-toplevel)/../gcp-parse35-results"}
  mkdir -p "$destination"
  gcloud compute scp --recurse "$instance:~/parse35-results/." "$destination" \
    --zone="$zone" "${gcloud_args[@]}"
}

check_quotas() {
  local global_json global_limit global_usage regional_limit
  global_json=$(gcloud compute project-info describe "${gcloud_args[@]}" \
    --format=json) || fail 'could not read global GPU quota'
  global_limit=$(jq -er '([.quotas[] | select(.metric == "GPUS_ALL_REGIONS")][0].limit // empty) | floor' \
    <<< "$global_json") || fail 'GPUS_ALL_REGIONS quota is unavailable'
  global_usage=$(jq -er '([.quotas[] | select(.metric == "GPUS_ALL_REGIONS")][0].usage // empty) | floor' \
    <<< "$global_json") || fail 'GPUS_ALL_REGIONS usage is unavailable'
  regional_limit=$(gcloud quotas info describe "$quota_id" \
    --service=compute.googleapis.com "${gcloud_args[@]}" --format=json | \
    jq -er --arg region "$region" \
      '([.dimensionsInfos[]? | select(.dimensions.region == $region) | .details.value][0] // "0") | tonumber | floor') || \
    fail 'could not read regional Spot GPU quota'
  printf 'required_gpus=1 regional_spot_quota=%s regional_limit=%s global_limit=%s global_usage=%s\n' \
    "$quota_id" "$regional_limit" "$global_limit" "$global_usage"
  ((regional_limit >= 1)) || fail "regional Spot $gpu_type quota is below 1 in $region"
  ((global_limit - global_usage >= 1)) || \
    fail 'GPUS_ALL_REGIONS has fewer than 1 available GPU'
}

check_ssh_cidr() {
  local octet
  [[ $ssh_cidr =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/32$ ]] ||
    fail 'set --ssh-cidr or GCP_SSH_CIDR to the operator public IPv4/32'
  IFS=. read -r -a octets <<< "${ssh_cidr%/32}"
  for octet in "${octets[@]}"; do
    ((10#$octet <= 255)) || fail 'invalid SSH IPv4 address'
  done
}

check_infrastructure() {
  gcloud compute machine-types describe "$machine" --zone="$zone" \
    "${gcloud_args[@]}" --format='value(name)' >/dev/null
  exact_image=$(gcloud compute images describe-from-family "$image_family" \
    --project=deeplearning-platform-release --format='value(name)')
  [[ -n $exact_image ]] || fail 'Deep Learning VM image not found'
  printf 'machine=%s zone=%s image=%s\n' "$machine" "$zone" "$exact_image"
  network=$(gcloud compute networks subnets describe "$subnet" \
    --region="$region" "${gcloud_args[@]}" --format='value(network)')
  network=${network##*/}
  [[ $network =~ ^[a-z]([-a-z0-9]*[a-z0-9])?$ ]] ||
    fail 'could not identify subnet network'
}

case $mode in
  plan)
    printf 'project=%s region=%s zone=%s gpu=%s machine=%s disk=%s\n' \
      "$project" "$region" "$zone" "$gpu_type" "$machine" "$disk"
    printf 'Public-IP Spot VM: no service account, 240m runtime cap, 200GiB boot\n'
    printf 'required_cuda_arch=%s runtime=%s source=%s\n' \
      "$required_arch" "${image:-UNCONFIGURED}" "${source_commit:-UNCONFIGURED}"
    printf 'Required: one regional Spot GPU, one available global GPU, operator IPv4/32\n'
    ;;
  quota)
    check_quotas
    ;;
  preflight)
    check_quotas; check_infrastructure; runtime_source; check_ssh_cidr
    printf 'Read-only prerequisites passed; firewall IAM, Spot capacity, and SSH remain unverified.\n'
    ;;
  execute)
    approval; check_quotas; check_infrastructure; runtime_source; check_ssh_cidr
    ((${#instance} <= 30)) || fail 'instance prefix must be at most 30 characters'
    instance="$instance-$(date -u +%m%d%H%M%S)-$RANDOM$RANDOM"
    vm_args=("$instance" --zone="$zone" "${gcloud_args[@]}")
    deny_rule="$instance-deny"
    allow_rule="$instance-ssh"
    [[ -z $(gcloud compute instances list --zones="$zone" \
      --filter="name=$instance" "${gcloud_args[@]}" --format='value(name)') ]] ||
      fail 'generated VM name already exists'
    vm_may_exist=0 deny_created=0 allow_created=0
    cleanup() {
      local status=$? remaining keep_boot=0
      trap - EXIT INT TERM
      if ((vm_may_exist)); then
        if ! remaining=$(gcloud compute instances list --zones="$zone" \
          --filter="name=$instance" "${gcloud_args[@]}" --format='value(name)'); then
          echo "Could not verify VM $instance; keeping firewall rules" >&2
          exit 1
        fi
        if [[ $remaining == "$instance" ]]; then
          if ! fetch_results; then
            echo 'Results fetch failed; retaining the boot disk for recovery' >&2
            keep_boot=1; status=1
          fi
          set -- --delete-disks=boot
          if ((keep_boot)); then set -- --keep-disks=boot; fi
          if ! gcloud compute instances delete "${vm_args[@]}" "$@"; then
            echo "Could not delete VM $instance; keeping firewall rules" >&2
            exit 1
          fi
          if ! remaining=$(gcloud compute instances list --zones="$zone" \
            --filter="name=$instance" "${gcloud_args[@]}" \
            --format='value(name)') || [[ -n $remaining ]]; then
            echo "Could not verify deletion of VM $instance; keeping firewall rules" >&2
            exit 1
          fi
          if ((keep_boot)); then
            printf 'Retained boot disk for recovery: %s\n' "$instance"
          fi
        else
          echo "VM $instance disappeared before results fetch; inspect its boot disk" >&2
          status=1
        fi
      fi
      if ((allow_created)) && \
        ! gcloud compute firewall-rules delete "$allow_rule" "${gcloud_args[@]}"; then
        echo "Could not delete firewall rule $allow_rule" >&2
        status=1
      fi
      if ((deny_created)) && \
        ! gcloud compute firewall-rules delete "$deny_rule" "${gcloud_args[@]}"; then
        echo "Could not delete firewall rule $deny_rule" >&2
        status=1
      fi
      exit "$status"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf 'validation_vm=%s\n' "$instance"
    gcloud compute firewall-rules create "$deny_rule" \
      --network="$network" --direction=INGRESS --priority=1000 \
      --action=DENY --rules=all --source-ranges=0.0.0.0/0 \
      --target-tags="$instance" --no-enable-logging "${gcloud_args[@]}"
    deny_created=1
    gcloud compute firewall-rules create "$allow_rule" \
      --network="$network" --direction=INGRESS --priority=900 \
      --action=ALLOW --rules=tcp:22 --source-ranges="$ssh_cidr" \
      --target-tags="$instance" --no-enable-logging "${gcloud_args[@]}"
    allow_created=1
    set --
    if [[ $gpu_type == a100-80gb ]]; then
      set -- --discard-local-ssds-at-termination-timestamp=true
    fi
    vm_may_exist=1
    gcloud compute instances create "${vm_args[@]}" --machine-type="$machine" \
      --image="$exact_image" --image-project=deeplearning-platform-release \
      --boot-disk-type="$disk" --boot-disk-size=200GB \
      --no-boot-disk-auto-delete --provisioning-model=SPOT \
      --instance-termination-action=DELETE \
      --maintenance-policy=TERMINATE --no-restart-on-failure \
      --max-run-duration=240m --no-service-account --no-scopes \
      --metadata=enable-oslogin=TRUE --stack-type=IPV4_ONLY --subnet="$subnet" \
      --tags="$instance" --labels=purpose=parse35-validation \
      "$@"
    external_ip=$(gcloud compute instances describe "${vm_args[@]}" \
      --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
    [[ -n $external_ip ]] || fail 'created VM has no external IPv4 address'
    for attempt in {1..20}; do
      if remote true >/dev/null 2>&1; then break; fi
      ((attempt < 20)) || fail 'SSH did not become ready; inspect VM serial output'
      sleep 15
    done
    remote 'mkdir -p ~/nemotron-parse35'
    gcloud compute scp "$root/gcp_guest.py" "$root/gcp_vm.sh" \
      "$root/ppl_worker.py" "$root/hf_ppl_worker.py" \
      "$root/stage_inputs.py" "$root/download_inputs.py" \
      "$instance:~/nemotron-parse35/" --zone="$zone" "${gcloud_args[@]}"
    remote "bash ~/nemotron-parse35/gcp_vm.sh stage '$image' '$source_commit' '$harness_hash' '$gpu_name' '$suite' '$required_arch'"
    remote "bash ~/nemotron-parse35/gcp_vm.sh run '$image' '$source_commit' '$harness_hash' '$gpu_name' '$suite' '$required_arch'"
    ;;
  *) fail "unknown mode: $mode" ;;
esac
