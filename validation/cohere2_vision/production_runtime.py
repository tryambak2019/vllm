# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared resumable validation phases for Modal and GCP."""

import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

from production_stage import (
    DATASET,
    DATASET_REVISION,
    MAX_MODEL_LEN,
    MODEL,
    PRODUCT,
    REVISION,
)

MAX_LOG_BYTES = 20 * 1024 * 1024
MAX_LOG_CHUNK_CHARS = 4096
PHASE_TIMEOUT = 4 * 3600
PHASES = {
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


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_phase(command: list[str], log: Path, environment: dict, commit) -> dict:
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
            for line in iter(lambda: process.stdout.readline(MAX_LOG_CHUNK_CHARS), ""):
                state["tail"] = (state["tail"] + [line.rstrip()])[-80:]
                encoded = line.encode(errors="replace")
                if state["bytes"] + len(encoded) <= MAX_LOG_BYTES:
                    output.write(line)
                    state["bytes"] += len(encoded)
                else:
                    state["truncated"] = True
                output.flush()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = False
    deadline = started + PHASE_TIMEOUT
    while process.poll() is None and time.monotonic() < deadline:
        try:
            process.wait(timeout=min(60, max(1, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            commit()
    if process.poll() is None:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
    returncode = process.wait()
    reader.join()
    assert process.stdout is not None
    process.stdout.close()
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
    if "non-finite prompt logprob" in tail:
        return "nonfinite_prompt_logprob"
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
    if "nvidia driver" in tail or "driver version is insufficient" in tail:
        return "gpu_driver_mismatch"
    if "nccl" in tail:
        return "gpu_collective_failure"
    if "checkpoint was offloaded from gpus" in tail:
        return "reference_offload"
    return "execution_error"


def validate(
    mode: str,
    cache: Path,
    results: Path,
    image: str,
    backend: str,
    expected_capability: tuple[int, int],
    minimum_memory_gib: int,
    tensor_parallel_size: int,
    commit=lambda: None,
) -> dict:
    if mode not in PHASES:
        raise ValueError("invalid validation mode")
    marker = json.loads((cache / "production-stage.json").read_text())
    expected = {
        "revision": REVISION,
        "model": MODEL,
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "product_commit": PRODUCT,
        "image": image,
        "max_model_len": MAX_MODEL_LEN,
        "scorer_sha256": _sha(Path("/validation/production_ppl.py")),
        "stage_sha256": _sha(Path("/validation/production_stage.py")),
        "samples": 60,
    }
    if any(marker.get(key) != value for key, value in expected.items()):
        raise RuntimeError("staged revisions differ from harness")
    import torch

    if torch.accelerator.device_count() != tensor_parallel_size:
        raise RuntimeError("unexpected GPU count")
    gpus = [torch.cuda.get_device_properties(i) for i in range(tensor_parallel_size)]
    if any(
        (gpu.major, gpu.minor) != expected_capability
        or gpu.total_memory < minimum_memory_gib * 1024**3
        for gpu in gpus
    ) or tuple(map(int, torch.version.cuda.split(".")[:2])) < (13, 1):
        raise RuntimeError("unexpected GPU capability, memory, or CUDA version")
    identity = {
        "image": image,
        "product_commit": PRODUCT,
        "model_revision": REVISION,
        "dataset_revision": DATASET_REVISION,
        "scorer_sha256": expected["scorer_sha256"],
        "max_model_len": MAX_MODEL_LEN,
        "tensor_parallel_size": tensor_parallel_size,
        "backend": backend,
    }
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :20
    ]
    run_dir = results / run_id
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
            "HF_HOME": str(cache),
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_RUN_DIR": str(run_dir),
            "VLLM_MAX_MODEL_LEN": str(MAX_MODEL_LEN),
            "VLLM_TENSOR_PARALLEL_SIZE": str(tensor_parallel_size),
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.monotonic()
    phase_results = []
    for phase in PHASES[mode]:
        command = ["/usr/bin/python3", "/validation/production_ppl.py", mode, phase]
        result = _run_phase(
            command, run_dir / f"{mode}-{phase}.log", environment, commit
        )
        phase_results.append({"phase": phase, **result})
        commit()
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
        "gpu_names": [gpu.name for gpu in gpus],
        "gpu_capability": list(expected_capability),
        "gpu_memory_bytes": [gpu.total_memory for gpu in gpus],
        "mode": mode,
        "product_commit": PRODUCT,
        "revision": REVISION,
        "image": image,
        "returncode": failed["returncode"] if failed else 0,
        "elapsed_seconds": time.monotonic() - started,
        "phases": phase_results,
        "failures": failures,
        "classification": _classify(failed) if failed else "passed",
    }
    (run_dir / f"{mode}-summary.json").write_text(json.dumps(run, indent=2))
    commit()
    if run["returncode"]:
        raise RuntimeError(
            f"{run['classification']}; results/{run_id}/{mode}-summary.json"
        )
    return run
