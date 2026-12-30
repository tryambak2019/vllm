# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm and verify the CI test inputs before offline GPU scoring."""

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from vllm.assets.image import ImageAsset
from vllm.transformers_utils.repo_utils import hf_api

MODEL = "nvidia/Nemotron-3.5-Parse"
MODEL_REVISION = "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423"
DATASET = "lmms-lab-encoder/llava-bench-in-the-wild"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline-check", action="store_true")
    offline = parser.parse_args().offline_check
    pinned = hf_api().snapshot_download(
        MODEL, revision=MODEL_REVISION, local_files_only=offline
    )
    current = hf_api().snapshot_download(MODEL, local_files_only=offline)
    dataset = load_dataset(DATASET, split="train")
    if len(dataset) != 60:
        raise RuntimeError(f"expected 60 CI examples, found {len(dataset)}")
    if not offline:
        ImageAsset("paper-11").pil_image_ext(ext="png")
    print(
        json.dumps(
            {
                "dataset_fingerprint": dataset._fingerprint,
                "examples": len(dataset),
                "model_main_commit": Path(current).name,
                "model_pinned_commit": Path(pinned).name,
                "offline_check": offline,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
