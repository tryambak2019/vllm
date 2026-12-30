# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm and verify the CI test inputs before offline GPU scoring."""

import argparse
import hashlib
import json
from pathlib import Path

from datasets import Image as DatasetImage
from datasets import load_dataset

from vllm.assets.image import ImageAsset
from vllm.transformers_utils.repo_utils import hf_api

MODEL = "nvidia/Nemotron-3.5-Parse"
MODEL_REVISION = "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423"
DATASET = "lmms-lab-encoder/llava-bench-in-the-wild"
MARKER = Path("/dataset/ci-inputs.json")


def dataset_digest(dataset) -> str:
    digest = hashlib.sha256()
    for row in dataset.cast_column("image", DatasetImage(decode=False)):
        text = json.dumps(
            [row["question"], row["gpt_answer"]], ensure_ascii=False
        ).encode()
        image = row["image"]
        pixels = image["bytes"]
        if pixels is None:
            pixels = Path(image["path"]).read_bytes()
        for part in (text, pixels):
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
    return digest.hexdigest()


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
    inputs = {
        "dataset_sha256": dataset_digest(dataset),
        "dataset_fingerprint": dataset._fingerprint,
        "examples": len(dataset),
        "model_main_commit": Path(current).name,
        "model_pinned_commit": Path(pinned).name,
    }
    if offline:
        expected = json.loads(MARKER.read_text())
        for key in (
            "dataset_sha256",
            "examples",
            "model_main_commit",
            "model_pinned_commit",
        ):
            if inputs[key] != expected[key]:
                raise RuntimeError(f"CI input mismatch: {key}")
    else:
        MARKER.write_text(json.dumps(inputs, indent=2, sort_keys=True) + "\n")
    print(json.dumps({**inputs, "offline_check": offline}, sort_keys=True))


if __name__ == "__main__":
    main()
