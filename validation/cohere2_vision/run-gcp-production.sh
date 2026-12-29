#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
worktree=$(git -C "$script_dir" rev-parse --show-toplevel)
[[ $(git -C "$worktree" branch --show-current) == issue-72871-cohere2-vision-b300-validation ]] || {
  echo 'Run from the production validation branch' >&2
  exit 1
}
action=${1:-}
[[ $action == stage || $action == results || $action == inference || \
   $action == inference-smoke || $action == ppl-smoke || $action == ppl-full ]] || {
  echo 'Usage: run-gcp-production.sh {stage|inference|inference-smoke|ppl-smoke|ppl-full|results [directory]}' >&2
  exit 1
}
: "${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
: "${GCP_ZONE:?Set GCP_ZONE to a G4 zone}"
: "${GCP_VALIDATION_DISK:?Set GCP_VALIDATION_DISK}"
: "${GCP_SSH_CIDR:?Set GCP_SSH_CIDR to your public IPv4 address/32}"
GCP_SUBNET=${GCP_SUBNET:-default}
[[ $GCP_PROJECT_ID =~ ^[a-z][a-z0-9-]{4,28}[a-z0-9]$ ]] || exit 1
[[ $GCP_ZONE =~ ^[a-z]+-[a-z0-9]+[0-9]-[a-z]$ ]] || exit 1
[[ $GCP_SUBNET =~ ^[a-z][a-z0-9-]{0,62}$ ]] || exit 1
[[ $GCP_VALIDATION_DISK =~ ^[a-z][a-z0-9-]{0,62}$ ]] || exit 1
[[ $GCP_SSH_CIDR =~ ^([0-9]{1,3}\.){3}[0-9]{1,3}/32$ ]] || exit 1
IFS=. read -r -a octets <<< "${GCP_SSH_CIDR%/32}"
for octet in "${octets[@]}"; do
  (( 10#$octet <= 255 )) || exit 1
done

gc=(gcloud --project="$GCP_PROJECT_ID")
compute=("${gc[@]}" compute)
image=${VLLM_IMAGE:-}
[[ $image =~ ^ghcr\.io/tryambak2019/vllm-cohere2-vision@sha256:[0-9a-f]{64}$ ]] || {
  echo 'Set VLLM_IMAGE to the G4 runnable digest' >&2
  exit 1
}
[[ -f ${VLLM_PROVENANCE:-} ]] || {
  echo 'Set VLLM_PROVENANCE to the G4 image-provenance.json' >&2
  exit 1
}
jq -e --arg image "$image" \
  --arg product '1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb' \
  '.image == $image and .product_commit == $product and
   .cuda_architecture == "12.0" and
   (.workflow_url | startswith("https://github.com/tryambak2019/vllm/actions/runs/"))' \
  "$VLLM_PROVENANCE" >/dev/null || {
  echo 'G4 image provenance does not match this validation checkout' >&2
  exit 1
}
for file in production_ppl.py production_stage.py production_runtime.py \
  gcp_worker.py gcp_vm.sh run-gcp-production.sh; do
  case $file in
    production_ppl.py) key=scorer_sha256 ;;
    run-gcp-production.sh) key=gcp_launcher_sha256 ;;
    *) key=${file%.*}_sha256 ;;
  esac
  [[ $(jq -r --arg key "$key" '.[$key] // empty' "$VLLM_PROVENANCE") == \
     $(shasum -a 256 "$script_dir/$file" | cut -d ' ' -f 1) ]] || {
    echo "G4 provenance differs from $file" >&2
    exit 1
  }
done

if [[ $action == stage ]]; then
  : "${GCP_STAGE_SERVICE_ACCOUNT:?Set CPU staging service account}"
  : "${GCP_HF_SECRET:?Set Secret Manager secret name}"
  [[ $GCP_HF_SECRET =~ ^[A-Za-z0-9_-]+$ ]] || exit 1
  [[ $GCP_STAGE_SERVICE_ACCOUNT == *@*.iam.gserviceaccount.com ]] || exit 1
elif [[ $action != results ]]; then
  [[ ${VLLM_GCP_GPU_APPROVED:-} == 1 ]] || {
    echo 'GPU allocation requires VLLM_GCP_GPU_APPROVED=1' >&2
    exit 1
  }
  if [[ $action == ppl-* && ${VLLM_PPL_REVIEWER_REQUESTED:-} != 1 ]]; then
    echo 'PPL requires VLLM_PPL_REVIEWER_REQUESTED=1 after reviewer request' >&2
    exit 1
  fi
fi

region=${GCP_ZONE%-*}
network_url=$("${compute[@]}" networks subnets describe "$GCP_SUBNET" \
  --region="$region" --format='value(network)')
network=${network_url##*/}
[[ $network =~ ^[a-z][a-z0-9-]{0,62}$ ]] || {
  echo 'Could not identify the subnet network' >&2
  exit 1
}

vm="cohere-$(date -u +%m%d%H%M%S)-$RANDOM$RANDOM"
deny_rule="$vm-deny"
allow_rule="$vm-ssh"
vm_may_exist=0
deny_created=0
allow_created=0
common=(--zone="$GCP_ZONE" --subnet="$GCP_SUBNET" --tags="$vm"
  --boot-disk-size=150GB --boot-disk-type=hyperdisk-balanced
  --disk="name=$GCP_VALIDATION_DISK,device-name=cohere-validation,mode=rw,auto-delete=no"
  --metadata=enable-oslogin=TRUE --max-run-duration=21600s
  --instance-termination-action=DELETE)
cleanup() {
  local status=$? remaining
  trap - EXIT INT TERM
  if (( vm_may_exist )); then
    if ! remaining=$("${compute[@]}" instances list --zones="$GCP_ZONE" \
      --filter="name=$vm" --format='value(name)'); then
      echo "Could not verify whether VM $vm still exists; keeping firewall rules" >&2
      exit 1
    fi
    if [[ $remaining == "$vm" ]] && \
      ! "${compute[@]}" instances delete "$vm" --zone="$GCP_ZONE" --quiet; then
      echo "Could not delete VM $vm; keeping firewall rules" >&2
      exit 1
    fi
    if ! remaining=$("${compute[@]}" instances list --zones="$GCP_ZONE" \
      --filter="name=$vm" --format='value(name)'); then
      echo "Could not verify deletion of VM $vm; keeping firewall rules" >&2
      exit 1
    fi
    if [[ -n $remaining ]]; then
      echo "VM $vm remains; keeping firewall rules" >&2
      exit 1
    fi
  fi
  if (( allow_created )) && \
    ! "${compute[@]}" firewall-rules delete "$allow_rule" --quiet; then
    echo "Could not delete firewall rule $allow_rule" >&2
    status=1
  fi
  if (( deny_created )) && \
    ! "${compute[@]}" firewall-rules delete "$deny_rule" --quiet; then
    echo "Could not delete firewall rule $deny_rule" >&2
    status=1
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
"${compute[@]}" firewall-rules create "$deny_rule" --network="$network" \
  --direction=INGRESS --priority=1000 --action=DENY --rules=all \
  --source-ranges=0.0.0.0/0 --target-tags="$vm" --no-enable-logging
deny_created=1
"${compute[@]}" firewall-rules create "$allow_rule" --network="$network" \
  --direction=INGRESS --priority=900 --action=ALLOW --rules=tcp:22 \
  --source-ranges="$GCP_SSH_CIDR" --target-tags="$vm" --no-enable-logging
allow_created=1
disk_users=$("${compute[@]}" disks describe "$GCP_VALIDATION_DISK" \
  --zone="$GCP_ZONE" --format=json 2>/dev/null || true)
if [[ -z $disk_users ]]; then
  [[ $action == stage ]] || { echo 'Stage the checkpoint first' >&2; exit 1; }
  "${compute[@]}" disks create "$GCP_VALIDATION_DISK" \
    --zone="$GCP_ZONE" --type=hyperdisk-balanced --size=350GB
else
  jq -e '((.users // []) | length) == 0' <<<"$disk_users" >/dev/null || {
    echo 'Validation disk is attached to another VM' >&2
    exit 1
  }
fi
vm_may_exist=1
if [[ $action == stage ]]; then
  "${compute[@]}" instances create "$vm" "${common[@]}" \
    --machine-type=n4-standard-16 \
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
    --image-project=ml-images \
    --service-account="$GCP_STAGE_SERVICE_ACCOUNT" --scopes=cloud-platform
elif [[ $action == results ]]; then
  "${compute[@]}" instances create "$vm" "${common[@]}" \
    --machine-type=n4-standard-8 \
    --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
    --no-service-account --no-scopes
else
  "${compute[@]}" instances create "$vm" "${common[@]}" \
    --machine-type=g4-standard-192 \
    --image-family=pytorch-2-9-cu129-ubuntu-2204-nvidia-580 \
    --image-project=ml-images --maintenance-policy=TERMINATE \
    --provisioning-model=SPOT --preemption-notice-duration=120s \
    --no-service-account --no-scopes
fi

ssh=("${compute[@]}" ssh "$vm" --zone="$GCP_ZONE")
scp=("${compute[@]}" scp --zone="$GCP_ZONE")
for attempt in {1..20}; do
  if "${ssh[@]}" --command=true >/dev/null 2>&1; then
    break
  fi
  if (( attempt == 20 )); then
    echo "SSH did not become ready for $vm" >&2
    exit 1
  fi
  sleep 15
done
"${scp[@]}" --recurse "$script_dir" "$vm:~/"
if [[ $action == stage ]]; then
  "${ssh[@]}" --command="bash ~/cohere2_vision/gcp_vm.sh stage '$image' '$GCP_PROJECT_ID' '$GCP_HF_SECRET'"
elif [[ $action == results ]]; then
  "${ssh[@]}" --command="bash ~/cohere2_vision/gcp_vm.sh results '$image'"
  destination=${2:-"$PWD/production-results"}
  mkdir -p "$destination"
  "${scp[@]}" --recurse "$vm:/mnt/cohere-validation/results/." "$destination/"
else
  "${ssh[@]}" --command="bash ~/cohere2_vision/gcp_vm.sh validate '$image' '$action' approved '${VLLM_PPL_REVIEWER_REQUESTED:-0}'"
fi
