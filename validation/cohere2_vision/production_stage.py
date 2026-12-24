# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage the pinned model and dataset without allocating a GPU."""

import hashlib
import json
import os
from pathlib import Path

from datasets import load_dataset
from production_ppl import inputs
from transformers import AutoConfig, AutoProcessor

MODEL = "CohereLabs/command-a-vision-07-2025"
REVISION = "e1016a8105950a626e7dd91b0a3030f7ae522411"
DATASET = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
PRODUCT = "1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb"
MAX_MODEL_LEN = 8192


def stage(cache: Path, image: str, token: str) -> dict:
    from vllm.transformers_utils.repo_utils import hf_api

    cache.mkdir(parents=True, exist_ok=True)
    hf_api().snapshot_download(MODEL, revision=REVISION, token=token)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, token=token)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, token=token)
    rows = load_dataset(DATASET, revision=DATASET_REVISION, split="train")
    if len(rows) != 60 or processor.image_token_id is None:
        raise RuntimeError("unexpected dataset or processor contract")
    processor.patch_size = config.vision_config.image_size // (
        config.vision_config.patch_size * config.downsample_factor
    )
    lengths = [
        len(processor(text=[prompt], images=[image])["input_ids"][0])
        for prompt, image in inputs(processor, len(rows))
    ]
    prompt, image_input = next(inputs(processor, 1, include_answer=False))
    lengths.append(len(processor(text=[prompt], images=[image_input])["input_ids"][0]))
    if max(lengths) + 1 > MAX_MODEL_LEN:
        raise RuntimeError(f"processed prompt exceeds {MAX_MODEL_LEN} tokens")
    marker = {
        "model": MODEL,
        "revision": REVISION,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "samples": len(rows),
        "max_prompt_tokens": max(lengths),
        "max_model_len": MAX_MODEL_LEN,
        "product_commit": PRODUCT,
        "image": image,
        "scorer_sha256": hashlib.sha256(
            Path(__file__).with_name("production_ppl.py").read_bytes()
        ).hexdigest(),
        "stage_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    marker_path = cache / "production-stage.json"
    temporary = marker_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(marker))
    temporary.replace(marker_path)
    return {**marker, "architecture": config.architectures}


if __name__ == "__main__":
    secret = Path(os.environ["HF_TOKEN_FILE"]).read_text().strip()
    print(
        json.dumps(stage(Path(os.environ["HF_HOME"]), os.environ["VLLM_IMAGE"], secret))
    )
