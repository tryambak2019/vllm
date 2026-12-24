# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run resumable production Cohere2 Vision validation on one B300."""

import json
import os
import subprocess
import time
from pathlib import Path

import modal

MODEL = "CohereLabs/command-a-vision-07-2025"
REVISION = "e1016a8105950a626e7dd91b0a3030f7ae522411"
DATASET = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
PRODUCT = "1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb"
CACHE = Path("/root/.cache/huggingface")
RESULTS = Path("/results")

image_ref = os.environ["VLLM_IMAGE"]
if "@sha256:" not in image_ref:
    raise ValueError("VLLM_IMAGE must be an immutable image digest")
image = modal.Image.from_registry(
    image_ref,
    setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
    add_python="3.14",
    platform="linux/amd64",
).add_local_file(
    "validation/cohere2_vision/production_ppl.py", "/validation/production_ppl.py"
)
cache = modal.Volume.from_name(
    "vllm-cohere2-vision-production-cache", create_if_missing=True, version=2
)
results = modal.Volume.from_name(
    "vllm-cohere2-vision-production-results", create_if_missing=True, version=2
)
app = modal.App("vllm-cohere2-vision-production-validation")


@app.function(
    image=image,
    volumes={CACHE: cache},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=4 * 3600,
)
def stage() -> dict:
    from datasets import load_dataset
    from transformers import AutoConfig, AutoProcessor

    from vllm.transformers_utils.repo_utils import hf_api

    hf_api().snapshot_download(MODEL, revision=REVISION, token=os.environ["HF_TOKEN"])
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION)
    rows = load_dataset(DATASET, revision=DATASET_REVISION, split="train")
    assert len(rows) == 60
    assert processor.image_token_id is not None
    marker = {
        "model": MODEL,
        "revision": REVISION,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "samples": len(rows),
    }
    (CACHE / "production-stage.json").write_text(json.dumps(marker))
    cache.commit()
    return {**marker, "architecture": config.architectures}


@app.function(
    image=image,
    volumes={CACHE: cache, RESULTS: results},
    gpu="B300",
    timeout=4 * 3600,
    block_network=True,
    max_containers=1,
)
def validate(mode: str) -> dict:
    if mode not in ("smoke", "full"):
        raise ValueError("mode must be smoke or full")
    marker = json.loads((CACHE / "production-stage.json").read_text())
    if marker["revision"] != REVISION or marker["dataset_revision"] != DATASET_REVISION:
        raise RuntimeError("staged revisions differ from harness")
    environment = {
        **os.environ,
        "HF_HOME": str(CACHE),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    environment.pop("HF_TOKEN", None)
    started = time.monotonic()
    phase_results = []
    for phase in ("vllm-on", "vllm-off", "transformers", "summary"):
        command = ["/usr/bin/python3", "/validation/production_ppl.py", mode, phase]
        output = subprocess.run(
            command,
            cwd="/vllm-workspace",
            env=environment,
            capture_output=True,
            text=True,
            timeout=3 * 3600,
        )
        phase_results.append(
            {
                "phase": phase,
                "returncode": output.returncode,
                "output_tail": (output.stdout + output.stderr)[-8000:],
            }
        )
        results.commit()
        if output.returncode:
            break
    run = {
        "mode": mode,
        "product_commit": PRODUCT,
        "revision": REVISION,
        "image": image_ref,
        "returncode": phase_results[-1]["returncode"],
        "elapsed_seconds": time.monotonic() - started,
        "phases": phase_results,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{mode}-latest.json").write_text(json.dumps(run, indent=2))
    results.commit()
    if run["returncode"]:
        raise RuntimeError(phase_results[-1]["output_tail"])
    return run


@app.local_entrypoint()
def main(mode: str = "smoke") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires VLLM_MODAL_GPU_APPROVED=1")
    print(json.dumps(validate.remote(mode), indent=2))


@app.local_entrypoint()
def stage_model() -> None:
    print(json.dumps(stage.remote(), indent=2))
