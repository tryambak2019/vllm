# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare default and max-padded decode CUDA graphs on one Modal GPU."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import os
import signal
import statistics
import subprocess
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import modal

APP_NAME = "vllm-plan-buffer-cudagraph"
DEFAULT_IMAGE = "ghcr.io/tryambak2019/vllm-plan-buffer-cudagraph:plan-buffer-dev"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
MODEL_MOUNT = Path("/models")
MODEL_DIR = MODEL_MOUNT / "qwen2.5-3b-instruct"
CACHE_MOUNT = Path("/compile-cache")
RESULTS_MOUNT = Path("/results")
CONCURRENCY_LEVELS = (1, 2, 4, 8, 16, 32, 64)
OUTPUT_TOKENS = 64

REGISTRY_IMAGE = os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE)
image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=[
        "ENTRYPOINT []",
        "CMD []",
    ],
).env(
    {
        "VLLM_IMAGE": REGISTRY_IMAGE,
        "VLLM_CACHE_ROOT": str(CACHE_MOUNT / "l4"),
        "VLLM_LOG_STATS_INTERVAL": "1",
    }
)
model_volume = modal.Volume.from_name(
    "vllm-plan-buffer-models", create_if_missing=True, version=2
)
cache_volume = modal.Volume.from_name(
    "vllm-plan-buffer-compile-cache", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-plan-buffer-results", create_if_missing=True, version=2
)
app = modal.App(APP_NAME)


def _request(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 30,
) -> tuple[int, bytes]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


@app.function(
    image=image,
    volumes={MODEL_MOUNT: model_volume},
    timeout=60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def stage_model() -> dict[str, Any]:
    """Download the pinned model without allocating a GPU."""
    from vllm.transformers_utils.repo_utils import hf_api

    marker = MODEL_DIR / ".plan-buffer-model.json"
    expected = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if marker.exists() and json.loads(marker.read_text()) == expected:
        return {**expected, "path": str(MODEL_DIR), "cached": True}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    hf_api().snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=MODEL_DIR,
    )
    marker.write_text(json.dumps(expected, indent=2) + "\n")
    model_volume.commit()
    return {**expected, "path": str(MODEL_DIR), "cached": False}


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def _gpu_memory_mib() -> int:
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sum(int(line.strip()) for line in output.splitlines() if line.strip())


class Server:
    def __init__(self, variant: str, run_dir: Path) -> None:
        self.variant = variant
        self.port = 8000
        self.log_path = run_dir / f"{variant}.log"
        self.log_handle = None
        self.process: subprocess.Popen[str] | None = None
        self.command: list[str] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> float:
        speculative = {
            "method": "ngram",
            "num_speculative_tokens": 7,
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 7,
        }
        self.command = [
            "vllm",
            "serve",
            str(MODEL_DIR),
            "--served-model-name",
            MODEL_ID,
            "--revision",
            MODEL_REVISION,
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "64",
            "--max-num-batched-tokens",
            "4096",
            "--gpu-memory-utilization",
            "0.88",
            "--speculative-config",
            json.dumps(speculative, separators=(",", ":")),
            "--cudagraph-metrics",
        ]
        if self.variant == "maxpad":
            self.command.extend(
                [
                    "--compilation-config",
                    '{"decode_cudagraph_capture_request_sizes":[64]}',
                ]
            )

        self.log_handle = self.log_path.open("w")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        started = time.monotonic()
        self.process = subprocess.Popen(
            self.command,
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        self.wait_ready()
        return time.monotonic() - started

    def wait_ready(self, timeout: float = 1200) -> None:
        deadline = time.monotonic() + timeout
        last_error = ""
        while time.monotonic() < deadline:
            assert self.process is not None
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"{self.variant} exited with {self.process.returncode}:\n"
                    f"{self.log_tail()}"
                )
            try:
                status, _ = _request("GET", f"{self.base_url}/health", timeout=3)
                if status == 200:
                    return
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(1)
        raise TimeoutError(f"server readiness timed out; last error: {last_error}")

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=20)
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.close()

    def log_tail(self, lines: int = 200) -> str:
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.flush()
        if not self.log_path.exists():
            return ""
        return "\n".join(
            self.log_path.read_text(errors="replace").splitlines()[-lines:]
        )


def _completion(base_url: str, start: threading.Event) -> dict[str, Any]:
    prompt = (" red blue green yellow" * 128) + " red blue"
    body = {
        "model": MODEL_ID,
        "prompt": prompt,
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0,
        "ignore_eos": True,
    }
    start.wait()
    started = time.monotonic()
    status, payload = _request(
        "POST", f"{base_url}/v1/completions", body=body, timeout=600
    )
    latency = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"completion failed ({status}): {payload.decode()}")
    response = json.loads(payload)
    text = response["choices"][0]["text"]
    return {
        "latency_seconds": latency,
        "completion_tokens": response["usage"]["completion_tokens"],
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _run_level(server: Server, concurrency: int) -> dict[str, Any]:
    start = threading.Event()
    wall_started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(_completion, server.base_url, start) for _ in range(concurrency)
        ]
        start.set()
        responses = [future.result() for future in futures]
    wall_seconds = time.monotonic() - wall_started
    latencies = [result["latency_seconds"] for result in responses]
    tokens = sum(result["completion_tokens"] for result in responses)
    hashes = sorted({result["output_sha256"] for result in responses})
    return {
        "concurrency": concurrency,
        "requests": concurrency,
        "completion_tokens": tokens,
        "wall_seconds": wall_seconds,
        "output_tokens_per_second": tokens / wall_seconds,
        "latency_seconds": {
            "mean": statistics.fmean(latencies),
            "p50": _percentile(latencies, 0.50),
            "p95": _percentile(latencies, 0.95),
            "max": max(latencies),
        },
        "output_sha256": hashes,
    }


def _graph_log_excerpt(path: Path) -> list[str]:
    lines = path.read_text(errors="replace").splitlines()
    keep = (
        "CUDAGraph Config Settings",
        "CUDAGraph Stats",
        "Unpadded Tokens",
        "Capture sizes:",
        "Runtime Mode",
        " | ",
    )
    return [line for line in lines if any(marker in line for marker in keep)][-200:]


def _run_variant(variant: str, run_dir: Path) -> dict[str, Any]:
    server = Server(variant, run_dir)
    stop_sampler = threading.Event()
    memory_samples: list[int] = []

    def sample_memory() -> None:
        while not stop_sampler.wait(0.5):
            with contextlib.suppress(Exception):
                memory_samples.append(_gpu_memory_mib())

    sampler = threading.Thread(target=sample_memory, daemon=True)
    sampler.start()
    try:
        startup_seconds = server.start()
        warmup = _run_level(server, 2)
        levels = [_run_level(server, level) for level in CONCURRENCY_LEVELS]
        time.sleep(2)
        return {
            "variant": variant,
            "command": server.command,
            "startup_seconds": startup_seconds,
            "warmup": warmup,
            "levels": levels,
            "peak_gpu_process_memory_mib": max(memory_samples, default=None),
        }
    finally:
        stop_sampler.set()
        sampler.join(timeout=2)
        server.stop()


@app.function(
    image=image,
    volumes={
        MODEL_MOUNT: model_volume,
        CACHE_MOUNT: cache_volume,
        RESULTS_MOUNT: results_volume,
    },
    timeout=3 * 60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def validate(order: str = "default,maxpad") -> dict[str, Any]:
    """Run both variants sequentially in one paid GPU allocation."""
    variants = order.split(",")
    if sorted(variants) != ["default", "maxpad"]:
        raise ValueError("order must contain default,maxpad exactly once")
    if not MODEL_DIR.exists():
        raise RuntimeError("model is not staged; run the stage entrypoint first")

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    started = time.monotonic()
    evidence: dict[str, Any] = {
        "run_id": run_id,
        "image": os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "order": variants,
        "concurrency_levels": CONCURRENCY_LEVELS,
        "output_tokens": OUTPUT_TOKENS,
        "gpu": subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,compute_cap,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        "variants": [],
    }
    try:
        for variant in variants:
            result = _run_variant(variant, run_dir)
            result["cudagraph_log_excerpt"] = _graph_log_excerpt(
                run_dir / f"{variant}.log"
            )
            evidence["variants"].append(result)
            cache_volume.commit()
            evidence_path.write_text(
                json.dumps(evidence, indent=2, sort_keys=True) + "\n"
            )

        by_name = {item["variant"]: item for item in evidence["variants"]}
        default_hashes = [
            level["output_sha256"] for level in by_name["default"]["levels"]
        ]
        maxpad_hashes = [
            level["output_sha256"] for level in by_name["maxpad"]["levels"]
        ]
        if default_hashes != maxpad_hashes:
            raise AssertionError("default and maxpad outputs differ")
        comparisons = []
        for default, maxpad in zip(
            by_name["default"]["levels"], by_name["maxpad"]["levels"]
        ):
            comparisons.append(
                {
                    "concurrency": default["concurrency"],
                    "throughput_ratio_maxpad_over_default": (
                        maxpad["output_tokens_per_second"]
                        / default["output_tokens_per_second"]
                    ),
                    "p50_latency_ratio_maxpad_over_default": (
                        maxpad["latency_seconds"]["p50"]
                        / default["latency_seconds"]["p50"]
                    ),
                }
            )
        default_peak = by_name["default"]["peak_gpu_process_memory_mib"]
        maxpad_peak = by_name["maxpad"]["peak_gpu_process_memory_mib"]
        memory_difference = (
            maxpad_peak - default_peak
            if default_peak is not None and maxpad_peak is not None
            else None
        )
        evidence["comparison"] = {
            "levels": comparisons,
            "peak_memory_difference_mib": memory_difference,
        }
        evidence["result"] = "passed"
        return evidence
    except BaseException as error:
        evidence.update(
            result="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        evidence["elapsed_seconds"] = time.monotonic() - started
        with contextlib.suppress(Exception):
            cache_volume.commit()
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()


@app.local_entrypoint()
def stage() -> None:
    print(json.dumps(stage_model.remote(), indent=2))


@app.local_entrypoint()
def main(gpu: str = "L4", order: str = "default,maxpad") -> None:
    result = validate.with_options(gpu=gpu).remote(order)
    print(json.dumps(result, indent=2))
