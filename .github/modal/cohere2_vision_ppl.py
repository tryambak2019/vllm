# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess

import modal

image_tag = os.environ["COHERE2_MODAL_IMAGE_TAG"]
gpu = os.environ.get("COHERE2_MODAL_GPU", "L4")

app = modal.App("cohere2-vision-ppl")
image = modal.Image.from_name(f"cohere2-vision:{image_tag}")
cache = modal.Volume.from_name("cohere2-vision-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu=gpu,
    timeout=60 * 60,
    volumes={"/root/.cache": cache},
)
def run_ppl() -> None:
    env = os.environ.copy()
    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    subprocess.run(
        [
            "python3",
            "-m",
            "pytest",
            "-v",
            "-s",
            "tests/models/multimodal/generation_ppl_test/test_cohere2_vision.py",
        ],
        check=True,
        cwd="/vllm-workspace",
        env=env,
    )


@app.local_entrypoint()
def main() -> None:
    run_ppl.remote()
