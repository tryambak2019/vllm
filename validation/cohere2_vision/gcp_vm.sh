#!/usr/bin/env bash
set -euo pipefail

action=${1:?expected stage, validate, or results}
image=${2:?expected immutable image}
mountpoint=/mnt/cohere-validation
device=/dev/disk/by-id/google-cohere-validation
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

sudo mkdir -p "$mountpoint"
if ! sudo blkid "$device" >/dev/null 2>&1; then
  [[ $action == stage ]] || { echo 'Validation disk is unformatted' >&2; exit 1; }
  sudo mkfs.ext4 -F "$device"
fi
if ! mountpoint -q "$mountpoint"; then
  sudo mount -o noatime,nosuid,nodev "$device" "$mountpoint"
fi
sudo mkdir -p "$mountpoint/cache" "$mountpoint/results"

case $action in
  stage)
    project=${3:?expected GCP project}
    secret=${4:?expected Secret Manager name}
    command -v docker >/dev/null || {
      sudo apt-get update -qq
      sudo apt-get install -y docker.io
    }
    secret_file=$(mktemp /dev/shm/cohere-hf.XXXXXX)
    trap 'rm -f "$secret_file"' EXIT
    chmod 600 "$secret_file"
    gcloud secrets versions access latest \
      --secret="$secret" --project="$project" > "$secret_file"
    sudo docker pull "$image"
    sudo docker run --rm --network bridge \
      --mount "type=bind,src=$mountpoint/cache,dst=/root/.cache/huggingface" \
      --mount "type=bind,src=$secret_file,dst=/run/secrets/hf_token,readonly" \
      --mount "type=bind,src=$script_dir,dst=/validation,readonly" \
      --env HF_HOME=/root/.cache/huggingface \
      --env HF_TOKEN_FILE=/run/secrets/hf_token \
      --env "VLLM_IMAGE=$image" \
      --entrypoint /usr/bin/python3 "$image" /validation/production_stage.py \
      2>&1 | sudo tee "$mountpoint/results/gcp-stage.log"
    sudo sync
    ;;
  validate)
    mode=${3:?expected validation mode}
    [[ ${4:-} == approved ]] || { echo 'GPU approval missing' >&2; exit 1; }
    attempt=$(date -u +%Y%m%dT%H%M%SZ)
    attempt_dir="$mountpoint/results/gcp-attempts"
    sudo mkdir -p "$attempt_dir"
    printf 'mode=%s\nimage=%s\nstarted_utc=%s\n' \
      "$mode" "$image" "$attempt" | sudo tee "$attempt_dir/$attempt.txt" >/dev/null
    # shellcheck disable=SC2329
    finish_attempt() {
      status=$?
      printf 'exit_code=%s\nended_utc=%s\n' \
        "$status" "$(date -u +%Y%m%dT%H%M%SZ)" | \
        sudo tee -a "$attempt_dir/$attempt.txt" >/dev/null
      sudo sync
    }
    trap finish_attempt EXIT
    {
      command -v nvidia-smi >/dev/null || {
        echo 'NVIDIA driver unavailable' >&2
        exit 1
      }
      driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n 1)
      if (( ${driver%%.*} < 580 )); then
        echo "NVIDIA driver $driver is too old for CUDA 13.2" >&2
        exit 1
      fi
      command -v docker >/dev/null || {
        echo 'Docker unavailable' >&2
        exit 1
      }
      if ! sudo docker info --format '{{json .Runtimes}}' | grep -q nvidia; then
        command -v nvidia-ctk >/dev/null || {
          echo 'NVIDIA Container Toolkit unavailable' >&2
          exit 1
        }
        sudo nvidia-ctk runtime configure --runtime=docker
        sudo systemctl restart docker
      fi
      sudo docker pull "$image"
    } 2>&1 | sudo tee "$attempt_dir/$attempt-preflight.log"
    nvidia-smi --query-gpu=name,memory.total,driver_version \
      --format=csv,noheader | sudo tee "$attempt_dir/$attempt-gpus.txt" >/dev/null
    set +e
    sudo docker run --rm --gpus all --network none --ipc=host \
      --mount "type=bind,src=$mountpoint/cache,dst=/root/.cache/huggingface" \
      --mount "type=bind,src=$mountpoint/results,dst=/results" \
      --mount "type=bind,src=$script_dir,dst=/validation,readonly" \
      --env "VLLM_IMAGE=$image" \
      --env VLLM_GCP_GPU_APPROVED=1 \
      --env NCCL_P2P_LEVEL=PHB \
      --env VLLM_PPL_REVIEWER_REQUESTED="${5:-0}" \
      --entrypoint /usr/bin/python3 "$image" \
      /validation/gcp_worker.py "$mode" 2>&1 | \
      sudo tee "$attempt_dir/$attempt-console.log"
    status=${PIPESTATUS[0]}
    set -e
    exit "$status"
    ;;
  results)
    sudo chown -R "$(id -u):$(id -g)" "$mountpoint/results"
    ;;
  *)
    echo 'Unknown action' >&2
    exit 1
    ;;
esac
