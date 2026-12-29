#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
image="ghcr.io/tryambak2019/vllm-cohere2-vision@sha256:$(printf '%064d' 0)"

jq -n --arg image "$image" \
  --arg scorer_sha256 "$(shasum -a 256 "$script_dir/production_ppl.py" | cut -d ' ' -f 1)" \
  --arg production_stage_sha256 "$(shasum -a 256 "$script_dir/production_stage.py" | cut -d ' ' -f 1)" \
  --arg production_runtime_sha256 "$(shasum -a 256 "$script_dir/production_runtime.py" | cut -d ' ' -f 1)" \
  --arg gcp_worker_sha256 "$(shasum -a 256 "$script_dir/gcp_worker.py" | cut -d ' ' -f 1)" \
  --arg gcp_vm_sha256 "$(shasum -a 256 "$script_dir/gcp_vm.sh" | cut -d ' ' -f 1)" \
  --arg gcp_launcher_sha256 "$(shasum -a 256 "$script_dir/run-gcp-production.sh" | cut -d ' ' -f 1)" \
  '{image: $image, product_commit: "1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb",
    cuda_architecture: "12.0", workflow_url: "https://github.com/tryambak2019/vllm/actions/runs/1",
    scorer_sha256: $scorer_sha256, production_stage_sha256: $production_stage_sha256,
    production_runtime_sha256: $production_runtime_sha256, gcp_worker_sha256: $gcp_worker_sha256,
    gcp_vm_sha256: $gcp_vm_sha256, gcp_launcher_sha256: $gcp_launcher_sha256}' \
  > "$scratch/provenance.json"

cat > "$scratch/gcloud" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$*" >> "$FAKE_GCLOUD_LOG"
case " $* " in
  *' compute disks describe '*)
    [[ ${FAKE_DISK_MISSING:-0} != 1 || -f $FAKE_DISK_FILE ]] || exit 1
    printf '{"users":[]}\n' ;;
  *' compute disks create '*) touch "$FAKE_DISK_FILE" ;;
  *' compute networks subnets describe '*)
    printf 'https://www.googleapis.com/compute/v1/projects/test/global/networks/default\n' ;;
  *' compute firewall-rules create '*)
    [[ ${FAKE_FAIL_ALLOW:-0} != 1 || $5 != *-ssh ]] ;;
  *' compute firewall-rules delete '*) ;;
  *' compute instances list '*)
    [[ ! -f $FAKE_VM_FILE ]] || cat "$FAKE_VM_FILE" ;;
  *' compute instances create '*) printf '%s\n' "$5" > "$FAKE_VM_FILE" ;;
  *' compute instances delete '*)
    [[ ${FAKE_FAIL_DELETE:-0} != 1 ]] || exit 1
    rm -f "$FAKE_VM_FILE" ;;
  *' compute ssh '*)
    if [[ $* == *--command=true* ]]; then
      count=0
      [[ ! -f $FAKE_SSH_PROBE_FILE ]] || count=$(< "$FAKE_SSH_PROBE_FILE")
      printf '%s\n' "$((count + 1))" > "$FAKE_SSH_PROBE_FILE"
      (( count >= ${FAKE_READY_FAILS:-0} )) || exit 1
    fi
    [[ ${FAKE_FAIL_SSH:-0} != 1 ]] ;;
  *' compute scp '*) ;;
  *) echo "Unexpected gcloud command: $*" >&2; exit 1 ;;
esac
EOF
chmod +x "$scratch/gcloud"
printf '#!/usr/bin/env bash\nexit 0\n' > "$scratch/sleep"
chmod +x "$scratch/sleep"
export PATH="$scratch:$PATH"
export FAKE_GCLOUD_LOG="$scratch/gcloud.log" FAKE_VM_FILE="$scratch/vm"
export FAKE_DISK_FILE="$scratch/disk"
export FAKE_SSH_PROBE_FILE="$scratch/ssh-probes"
export GCP_PROJECT_ID=gcplab20250706 GCP_ZONE=us-central1-b
export GCP_SSH_CIDR=203.0.113.5/32 GCP_VALIDATION_DISK=cohere-test
export VLLM_PROVENANCE="$scratch/provenance.json" VLLM_IMAGE="$image"
unset GCP_SUBNET

"$script_dir/run-gcp-production.sh" results "$scratch/results"
awk '
  /firewall-rules create .*deny/ {deny=NR}
  /firewall-rules create .*ssh/ {allow=NR}
  /instances create/ {vm=NR}
  /instances delete/ {deleted=NR}
  /firewall-rules delete .*ssh/ {allow_deleted=NR}
  /firewall-rules delete .*deny/ {deny_deleted=NR}
  END {exit !(deny < allow && allow < vm && vm < deleted &&
               deleted < allow_deleted && allow_deleted < deny_deleted)}
' "$FAKE_GCLOUD_LOG"
[[ ! -f $FAKE_VM_FILE ]]
[[ $(< "$FAKE_GCLOUD_LOG") != *--tunnel-through-iap* ]]
[[ $(< "$FAKE_GCLOUD_LOG") != *--no-address* ]]
[[ $(< "$FAKE_GCLOUD_LOG") == *--max-run-duration=21600s* ]]

: > "$FAKE_GCLOUD_LOG"
rm -f "$FAKE_SSH_PROBE_FILE"
FAKE_READY_FAILS=2 "$script_dir/run-gcp-production.sh" results "$scratch/results"
[[ $(< "$FAKE_SSH_PROBE_FILE") == 3 ]]
[[ ! -f $FAKE_VM_FILE ]]

: > "$FAKE_GCLOUD_LOG"
FAKE_DISK_MISSING=1 GCP_STAGE_SERVICE_ACCOUNT=cohere@test.iam.gserviceaccount.com \
  GCP_HF_SECRET=test-secret "$script_dir/run-gcp-production.sh" stage
[[ $(< "$FAKE_GCLOUD_LOG") == *--service-account=cohere@test.iam.gserviceaccount.com* ]]
[[ -f $FAKE_DISK_FILE ]]
[[ $(< "$FAKE_GCLOUD_LOG") == *--size=350GB* ]]
awk '
  /firewall-rules create .*ssh/ {allow=NR}
  /disks create/ {disk=NR}
  /instances create/ {vm=NR}
  END {exit !(allow < disk && disk < vm)}
' "$FAKE_GCLOUD_LOG"
[[ ! -f $FAKE_VM_FILE ]]

: > "$FAKE_GCLOUD_LOG"
VLLM_GCP_GPU_APPROVED=1 "$script_dir/run-gcp-production.sh" inference
[[ $(< "$FAKE_GCLOUD_LOG") == *--provisioning-model=SPOT* ]]
[[ $(< "$FAKE_GCLOUD_LOG") == *--no-service-account* ]]
[[ ! -f $FAKE_VM_FILE ]]

: > "$FAKE_GCLOUD_LOG"
rm -f "$FAKE_DISK_FILE"
if FAKE_DISK_MISSING=1 FAKE_FAIL_ALLOW=1 \
  GCP_STAGE_SERVICE_ACCOUNT=cohere@test.iam.gserviceaccount.com \
  GCP_HF_SECRET=test-secret "$script_dir/run-gcp-production.sh" stage \
  > /dev/null 2> "$scratch/failure.log"; then
  echo 'Expected firewall creation failure' >&2
  exit 1
fi
[[ ! -f $FAKE_DISK_FILE ]]
[[ ! -f $FAKE_VM_FILE ]]
[[ $(< "$FAKE_GCLOUD_LOG") == *'firewall-rules delete'*-deny* ]]

: > "$FAKE_GCLOUD_LOG"
if FAKE_FAIL_SSH=1 "$script_dir/run-gcp-production.sh" results \
  "$scratch/results" > /dev/null 2> "$scratch/failure.log"; then
  echo 'Expected SSH failure' >&2
  exit 1
fi
[[ ! -f $FAKE_VM_FILE ]]
[[ $(< "$FAKE_GCLOUD_LOG") == *'firewall-rules delete'* ]]
[[ $(< "$scratch/failure.log") == *'SSH did not become ready'* ]]

: > "$FAKE_GCLOUD_LOG"
if FAKE_FAIL_DELETE=1 "$script_dir/run-gcp-production.sh" results \
  "$scratch/results" > /dev/null 2> "$scratch/failure.log"; then
  echo 'Expected VM deletion failure' >&2
  exit 1
fi
[[ -f $FAKE_VM_FILE ]]
[[ $(< "$FAKE_GCLOUD_LOG") != *'firewall-rules delete'* ]]
[[ $(< "$scratch/failure.log") == *'keeping firewall rules'* ]]
echo 'GCP launcher lifecycle passed without GCP resources'
