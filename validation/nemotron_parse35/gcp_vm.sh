#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

mode=$1 image=$2 source_commit=$3 harness_hash=$4 gpu_name=$5 suite=$6 cuda_arch=$7
case $mode in stage|run) ;; *) exit 2 ;; esac
cd "$HOME"
mkdir -p parse35-models parse35-dataset parse35-results
trap 'sudo chown -R "$(id -u):$(id -g)" "$HOME/parse35-results"' EXIT

# The base Deep Learning VM supplies the NVIDIA driver. Docker and the
# container runtime are installed from Ubuntu and NVIDIA signed apt sources.
if ! command -v docker >/dev/null || ! command -v nvidia-ctk >/dev/null; then
  sudo apt-get update -qq
  sudo apt-get install -y --no-install-recommends docker.io ca-certificates curl gnupg2
  if ! command -v nvidia-ctk >/dev/null; then
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
      sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
      sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
      sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update -qq
    toolkit_version=1.20.3-1
    sudo apt-get install -y --no-install-recommends \
      "nvidia-container-toolkit=$toolkit_version" \
      "nvidia-container-toolkit-base=$toolkit_version" \
      "libnvidia-container-tools=$toolkit_version" \
      "libnvidia-container1=$toolkit_version"
  fi
  sudo nvidia-ctk runtime configure --runtime=docker
  sudo systemctl restart docker
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sudo docker pull "$image"
mounts=(
  -v "$HOME/nemotron-parse35:/opt/nemotron-parse35:ro"
  -v "$HOME/parse35-models:/models"
  -v "$HOME/parse35-dataset:/dataset"
  -v "$HOME/parse35-results:/results"
  -e HF_HOME=/models/hf-cache
  -e VLLM_ASSETS_CACHE=/dataset/assets
  -e VLLM_TEST_NEMOTRON_PARSE35_MODEL=/models/nemotron-3.5-parse
)
if [[ $mode == stage ]]; then
  sudo docker run --rm --network=bridge "${mounts[@]}" \
    --entrypoint python "$image" /opt/nemotron-parse35/gcp_guest.py stage
else
  sudo docker run --rm --network=none --gpus=all --shm-size=8g \
    "${mounts[@]}" --entrypoint python "$image" \
    /opt/nemotron-parse35/gcp_guest.py run --suite "$suite" \
    --gpu-name "$gpu_name" --cuda-arch "$cuda_arch" --image "$image" \
    --source-commit "$source_commit" --harness-sha256 "$harness_hash"
fi
