# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Download immutable public inputs with vLLM's tagged Hugging Face client."""

from pathlib import Path

from vllm.transformers_utils.repo_utils import hf_api

MODEL_ID = "nvidia/Nemotron-3.5-Parse"
MODEL_REVISION = "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423"
DATASET_ID = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
MODEL_DIR = Path("/models/nemotron-3.5-parse")
DATASET_SNAPSHOT = Path("/dataset/snapshot")


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_SNAPSHOT.mkdir(parents=True, exist_ok=True)
    hf_api().snapshot_download(
        repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=MODEL_DIR
    )
    hf_api().snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        revision=DATASET_REVISION,
        local_dir=DATASET_SNAPSHOT,
    )


if __name__ == "__main__":
    main()
