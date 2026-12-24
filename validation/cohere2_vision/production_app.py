# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run resumable production Cohere2 Vision validation on one B300."""

import json
import os
from pathlib import Path

import modal

image_ref = os.environ["VLLM_IMAGE"]
prefix = "ghcr.io/tryambak2019/vllm-cohere2-vision@sha256:"
digest = image_ref.removeprefix(prefix)
if (
    not image_ref.startswith(prefix)
    or len(digest) != 64
    or any(character not in "0123456789abcdef" for character in digest)
):
    raise ValueError("VLLM_IMAGE must be the immutable validation image digest")
image = modal.Image.from_registry(
    image_ref,
    setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
    add_python="3.14",
    platform="linux/amd64",
)
for name in ("production_ppl.py", "production_stage.py", "production_runtime.py"):
    image = image.add_local_file(
        f"validation/cohere2_vision/{name}", f"/validation/{name}"
    )
cache_path = Path("/root/.cache/huggingface")
results_path = Path("/results")
cache = modal.Volume.from_name(
    "vllm-cohere2-vision-production-cache", create_if_missing=True, version=2
)
results = modal.Volume.from_name(
    "vllm-cohere2-vision-production-results", create_if_missing=True, version=2
)
app = modal.App("vllm-cohere2-vision-production-validation")


@app.function(
    image=image,
    volumes={cache_path: cache},
    secrets=[modal.Secret.from_name("huggingface")],
    timeout=4 * 3600,
)
def stage() -> dict:
    import sys

    sys.path.insert(0, "/validation")
    from production_stage import stage as stage_inputs

    result = stage_inputs(cache_path, image_ref, os.environ["HF_TOKEN"])
    cache.commit()
    return result


@app.function(
    image=image,
    volumes={cache_path: cache, results_path: results},
    gpu="B300",
    timeout=20 * 3600,
    block_network=True,
    max_containers=1,
)
def validate(mode: str) -> dict:
    import sys

    sys.path.insert(0, "/validation")
    from production_runtime import validate as run_validation

    return run_validation(
        mode,
        cache_path,
        results_path,
        image_ref,
        "modal-b300",
        (10, 3),
        250,
        1,
        results.commit,
    )


@app.local_entrypoint()
def main(mode: str = "inference-smoke") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires VLLM_MODAL_GPU_APPROVED=1")
    if mode.startswith("ppl-") and os.environ.get("VLLM_PPL_REVIEWER_REQUESTED") != "1":
        raise RuntimeError("PPL requires VLLM_PPL_REVIEWER_REQUESTED=1")
    print(json.dumps(validate.remote(mode), indent=2))


@app.local_entrypoint()
def stage_model() -> None:
    print(json.dumps(stage.remote(), indent=2))
