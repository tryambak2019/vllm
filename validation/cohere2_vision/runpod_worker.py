# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the shared Cohere2 Vision validator on one Runpod B300."""

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import uuid
from pathlib import Path

from production_runtime import validate

ROOT = Path("/validation")


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def preflight() -> dict:
    import torch

    if sys.version_info[:2] != (3, 14) or platform.machine() != "x86_64":
        raise RuntimeError("unexpected Python or CPU architecture")
    if not torch.cuda.is_available() or torch.accelerator.device_count() != 1:
        raise RuntimeError("expected exactly one available CUDA GPU")
    gpu = torch.cuda.get_device_properties(0)
    if (gpu.major, gpu.minor) != (10, 3) or gpu.total_memory < 250 * 1024**3:
        raise RuntimeError("expected one B300 with at least 250 GiB VRAM")
    if tuple(map(int, torch.version.cuda.split(".")[:2])) < (13, 2):
        raise RuntimeError("container CUDA must be at least 13.2")
    arches = torch.cuda.get_arch_list()
    if not {"sm_100", "sm_103"}.intersection(arches):
        raise RuntimeError("PyTorch lacks B300-compatible CUDA code")
    if torch.ones(1, device="cuda").add_(1).item() != 2:
        raise RuntimeError("CUDA arithmetic failed")
    from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

    logits = torch.linspace(-8, 8, 256000, device="cuda", dtype=torch.float16)[None, :]
    token_ids = torch.tensor([[255000]], device="cuda")
    observed = compute_token_logprobs(logits, token_ids)
    expected = torch.log_softmax(logits.float(), dim=-1).gather(1, token_ids)
    if not torch.allclose(observed, expected, atol=1e-3, rtol=1e-3):
        raise RuntimeError("prompt logprob kernel mismatch on B300")
    driver = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=driver_version,name,memory.total",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return {
        "gpu": gpu.name,
        "gpu_capability": [gpu.major, gpu.minor],
        "gpu_memory_bytes": gpu.total_memory,
        "nvidia_smi": driver.stdout.strip(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_arches": arches,
        "transformers": importlib.metadata.version("transformers"),
        "vllm": importlib.metadata.version("vllm"),
    }


def main(mode: str) -> int:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    attempt = ROOT / "attempts" / f"{stamp}-{uuid.uuid4().hex[:8]}"
    attempt.mkdir(parents=True, exist_ok=False)
    record = {
        "mode": mode,
        "started_at": time.time(),
        "image": os.environ.get("VLLM_IMAGE"),
    }
    try:
        if os.environ.get("VLLM_RUNPOD_GPU_APPROVED") != "1":
            raise RuntimeError("GPU allocation was not approved")
        if (
            mode.startswith("ppl-")
            and os.environ.get("VLLM_PPL_REVIEWER_REQUESTED") != "1"
        ):
            raise RuntimeError("PPL mode requires reviewer request")
        record["preflight"] = preflight()
        write_json(attempt / "preflight.json", record["preflight"])
        print(json.dumps(record["preflight"]), flush=True)
        arguments = (
            ROOT / "hf",
            ROOT / "results",
            os.environ["VLLM_IMAGE"],
            "runpod-b300",
            (10, 3),
            250,
            1,
        )
        if mode == "ppl-full":
            record["smoke"] = validate("ppl-smoke", *arguments)
        record["result"] = validate(mode, *arguments)
        record["returncode"] = 0
    except BaseException:
        record["returncode"] = 1
        record["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        record["ended_at"] = time.time()
        write_json(attempt / "attempt.json", record)
        print(f"COHERE_RUNPOD_EXIT={record['returncode']}", flush=True)
    return record["returncode"]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
