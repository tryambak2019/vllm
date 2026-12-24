# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run resumable production Cohere2 Vision validation on one B300."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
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
MAX_MODEL_LEN = 8192
MAX_LOG_BYTES = 20 * 1024 * 1024
PHASE_TIMEOUT = 4 * 3600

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
    if len(rows) != 60 or processor.image_token_id is None:
        raise RuntimeError("unexpected dataset or processor contract")
    processor.patch_size = config.vision_config.image_size // (
        config.vision_config.patch_size * config.downsample_factor
    )
    sys.path.insert(0, "/validation")
    from production_ppl import inputs

    lengths = [
        len(processor(text=[prompt], images=[image])["input_ids"][0])
        for prompt, image in inputs(processor, len(rows))
    ]
    inference_prompt, inference_image = next(inputs(processor, 1, include_answer=False))
    lengths.append(
        len(
            processor(text=[inference_prompt], images=[inference_image])["input_ids"][0]
        )
    )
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
        "image": image_ref,
        "scorer_sha256": hashlib.sha256(
            Path("/validation/production_ppl.py").read_bytes()
        ).hexdigest(),
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (CACHE / "production-stage.json").write_text(json.dumps(marker))
    cache.commit()
    return {**marker, "architecture": config.architectures}


def _run_phase(command: list[str], log: Path, environment: dict) -> dict:
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd="/vllm-workspace",
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    state = {"bytes": 0, "truncated": False, "tail": []}

    def drain():
        assert process.stdout is not None
        with log.open("w") as output:
            for line in process.stdout:
                state["tail"] = (state["tail"] + [line.rstrip()])[-80:]
                encoded = line.encode(errors="replace")
                if state["bytes"] + len(encoded) <= MAX_LOG_BYTES:
                    output.write(line)
                    state["bytes"] += len(encoded)
                else:
                    state["truncated"] = True

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = False
    deadline = started + PHASE_TIMEOUT
    while process.poll() is None and time.monotonic() < deadline:
        try:
            process.wait(timeout=min(60, max(1, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            results.commit()
    if process.poll() is None:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
    returncode = process.wait()
    reader.join()
    return {
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": log.name,
        "log_bytes": state["bytes"],
        "log_truncated": state["truncated"],
        "log_tail": state["tail"],
    }


def _classify(phase: dict) -> str:
    tail = "\n".join(phase["log_tail"]).lower()
    if phase["timed_out"]:
        return "timeout"
    if "out of memory" in tail:
        return "gpu_out_of_memory"
    if "no space left" in tail:
        return "storage_exhausted"
    if "processed prompt exceeds" in tail or "maximum context length" in tail:
        return "prompt_too_long"
    if "assert abs" in tail or "ppl mismatch" in tail:
        return "ppl_mismatch"
    if "not found in the cached" in tail:
        return "staged_input_missing"
    return "execution_error"


@app.function(
    image=image,
    volumes={CACHE: cache, RESULTS: results},
    gpu="B300",
    timeout=20 * 3600,
    block_network=True,
    max_containers=1,
)
def validate(mode: str) -> dict:
    phases = {
        "inference": ("inference-off", "inference-on", "inference-summary"),
        "inference-smoke": (
            "combined-off",
            "combined-on",
            "inference-summary",
            "transformers",
            "summary",
        ),
        "ppl-smoke": ("vllm-on", "vllm-off", "transformers", "summary"),
        "ppl-full": ("vllm-on", "vllm-off", "transformers", "summary"),
    }
    if mode not in phases:
        raise ValueError("invalid validation mode")
    marker = json.loads((CACHE / "production-stage.json").read_text())
    if any(
        marker.get(key) != value
        for key, value in {
            "revision": REVISION,
            "model": MODEL,
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "product_commit": PRODUCT,
            "image": image_ref,
            "max_model_len": MAX_MODEL_LEN,
            "scorer_sha256": hashlib.sha256(
                Path("/validation/production_ppl.py").read_bytes()
            ).hexdigest(),
            "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "samples": 60,
        }.items()
    ):
        raise RuntimeError("staged revisions differ from harness")
    import torch

    gpu = torch.cuda.get_device_properties(0)
    if (
        (gpu.major, gpu.minor) != (10, 3)
        or gpu.total_memory < 250 * 1024**3
        or tuple(map(int, torch.version.cuda.split(".")[:2])) < (13, 1)
    ):
        raise RuntimeError("expected B300, >=250 GiB, and CUDA >=13.1")
    identity = {
        "image": image_ref,
        "product_commit": PRODUCT,
        "model_revision": REVISION,
        "dataset_revision": DATASET_REVISION,
        "scorer_sha256": hashlib.sha256(
            Path("/validation/production_ppl.py").read_bytes()
        ).hexdigest(),
        "max_model_len": MAX_MODEL_LEN,
    }
    encoded_identity = json.dumps(identity, sort_keys=True).encode()
    run_id = hashlib.sha256(encoded_identity).hexdigest()[:20]
    run_dir = RESULTS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    environment = {
        key: value
        for key, value in os.environ.items()
        if not any(
            word in key.upper()
            for word in ("TOKEN", "SECRET", "PASSWORD", "AUTH", "API_KEY")
        )
    }
    environment.update(
        {
            "HF_HOME": str(CACHE),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_RUN_DIR": str(run_dir),
            "VLLM_MAX_MODEL_LEN": str(MAX_MODEL_LEN),
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.monotonic()
    phase_results = []
    for phase in phases[mode]:
        command = ["/usr/bin/python3", "/validation/production_ppl.py", mode, phase]
        result = _run_phase(command, run_dir / f"{mode}-{phase}.log", environment)
        phase_results.append({"phase": phase, **result})
        results.commit()
        if result["returncode"]:
            if mode != "inference-smoke" or phase not in (
                "combined-off",
                "combined-on",
            ):
                break
            if _classify(result) in ("storage_exhausted", "timeout"):
                break
            normalized = phase == "combined-on"
            if not (run_dir / f"inference-{normalized}.json").exists():
                break
        if phase == "inference-summary" and any(
            item["returncode"] for item in phase_results
        ):
            break
    failed = next((item for item in phase_results if item["returncode"]), None)
    failures = [
        {"phase": item["phase"], "classification": _classify(item)}
        for item in phase_results
        if item["returncode"]
    ]
    run = {
        "identity": identity,
        "run_id": run_id,
        "gpu_name": gpu.name,
        "gpu_capability": [gpu.major, gpu.minor],
        "gpu_memory_bytes": gpu.total_memory,
        "mode": mode,
        "product_commit": PRODUCT,
        "revision": REVISION,
        "image": image_ref,
        "returncode": failed["returncode"] if failed else 0,
        "elapsed_seconds": time.monotonic() - started,
        "phases": phase_results,
        "failures": failures,
    }
    classification = _classify(failed) if failed else "passed"
    run["classification"] = classification
    (run_dir / f"{mode}-summary.json").write_text(json.dumps(run, indent=2))
    results.commit()
    if run["returncode"]:
        raise RuntimeError(
            f"{run['classification']}; results/{run_id}/{mode}-summary.json"
        )
    return run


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
