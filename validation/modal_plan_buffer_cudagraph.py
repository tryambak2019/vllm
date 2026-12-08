# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare default and buffered decode CUDA graph plans on one Modal GPU."""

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
from collections import Counter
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
CONCURRENCY_LEVELS = (1, 2, 4, 8, 16, 32, 63, 64)
OUTPUT_TOKENS = 64
MEASUREMENT_ROUNDS = 2
VARIANT_CAPTURE_SIZES: dict[str, list[int] | None] = {
    "default": None,
    "buffered": [1, 8, 16, 32, 64],
}
TRACE_REQUEST_COUNTS = (1, 2, 4, 8, 16, 32, 64)

REGISTRY_IMAGE = os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE)
image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=[
        "ENTRYPOINT []",
        "CMD []",
    ],
    add_python="3.14",
    platform="linux/amd64",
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
    marker = MODEL_DIR / ".plan-buffer-model.json"
    expected = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if marker.exists() and json.loads(marker.read_text()) == expected:
        return {**expected, "path": str(MODEL_DIR), "cached": True}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    download_code = (
        "from vllm.transformers_utils.repo_utils import hf_api; "
        "import sys; hf_api().snapshot_download(repo_id=sys.argv[1], "
        "revision=sys.argv[2], local_dir=sys.argv[3])"
    )
    subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            download_code,
            MODEL_ID,
            MODEL_REVISION,
            str(MODEL_DIR),
        ],
        check=True,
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
            "--generation-config",
            "vllm",
            "--max-model-len",
            "4096",
            "--max-num-seqs",
            "64",
            "--max-num-batched-tokens",
            "4096",
            "--enable-prefix-caching",
            "--speculative-config",
            json.dumps(speculative, separators=(",", ":")),
            "--cudagraph-metrics",
        ]
        if capture_sizes := VARIANT_CAPTURE_SIZES[self.variant]:
            self.command.extend(
                [
                    "--compilation-config",
                    json.dumps(
                        {"decode_cudagraph_capture_request_sizes": capture_sizes},
                        separators=(",", ":"),
                    ),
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

    def wait_ready(self, timeout: float = 900) -> None:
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
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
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
        "seed": 0,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    start.wait()
    started = time.monotonic()
    status, payload = _request(
        "POST", f"{base_url}/v1/completions", body=body, timeout=180
    )
    latency = time.monotonic() - started
    if status != 200:
        raise RuntimeError(f"completion failed ({status}): {payload.decode()}")
    response = json.loads(payload)
    if response["usage"]["completion_tokens"] != OUTPUT_TOKENS:
        raise RuntimeError(
            "completion returned "
            f"{response['usage']['completion_tokens']} tokens, expected "
            f"{OUTPUT_TOKENS}"
        )
    choice = response["choices"][0]
    text = choice["text"]
    token_ids = choice.get("token_ids")
    if not isinstance(token_ids, list) or len(token_ids) != OUTPUT_TOKENS:
        raise RuntimeError("completion did not return the expected token IDs")
    return {
        "latency_seconds": latency,
        "completion_tokens": response["usage"]["completion_tokens"],
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text": text,
        "token_ids": token_ids,
    }


def _group_outputs(responses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, ...], dict[str, Any]] = {}
    for response in responses:
        token_ids = tuple(response["token_ids"])
        if token_ids not in groups:
            groups[token_ids] = {
                "count": 0,
                "output_sha256": response["output_sha256"],
                "text": response["text"],
                "token_ids": list(token_ids),
            }
        groups[token_ids]["count"] += 1
    return sorted(
        groups.values(), key=lambda group: (-group["count"], group["token_ids"])
    )


def _run_level_once(server: Server, concurrency: int) -> dict[str, Any]:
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
    outputs = _group_outputs(responses)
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
        "output_sha256": sorted(output["output_sha256"] for output in outputs),
        "outputs": outputs,
    }


def _run_level(
    server: Server, concurrency: int, rounds: int = MEASUREMENT_ROUNDS
) -> dict[str, Any]:
    results = [_run_level_once(server, concurrency) for _ in range(rounds)]
    hashes = sorted(
        {output_hash for result in results for output_hash in result["output_sha256"]}
    )
    return {
        "concurrency": concurrency,
        "rounds": results,
        "completion_tokens": sum(result["completion_tokens"] for result in results),
        "median_output_tokens_per_second": statistics.median(
            result["output_tokens_per_second"] for result in results
        ),
        "latency_seconds": {
            "median_of_round_p50": statistics.median(
                result["latency_seconds"]["p50"] for result in results
            ),
            "max_observed": max(result["latency_seconds"]["max"] for result in results),
        },
        "output_sha256": hashes,
    }


def _output_counter(level: dict[str, Any]) -> Counter[tuple[int, ...]]:
    counter: Counter[tuple[int, ...]] = Counter()
    for round_result in level["rounds"]:
        for output in round_result["outputs"]:
            counter[tuple(output["token_ids"])] += output["count"]
    return counter


def _first_divergence(
    left: tuple[int, ...], right: tuple[int, ...]
) -> dict[str, int | None] | None:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return {
                "index": index,
                "default_token_id": left_token,
                "candidate_token_id": right_token,
            }
    if len(left) == len(right):
        return None
    index = min(len(left), len(right))
    return {
        "index": index,
        "default_token_id": left[index] if index < len(left) else None,
        "candidate_token_id": right[index] if index < len(right) else None,
    }


def _compare_outputs(
    default: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    default_outputs = _output_counter(default)
    candidate_outputs = _output_counter(candidate)
    default_dominant, default_count = default_outputs.most_common(1)[0]
    candidate_dominant, candidate_count = candidate_outputs.most_common(1)[0]
    return {
        "exact_multiset_match": default_outputs == candidate_outputs,
        "shared_requests": sum((default_outputs & candidate_outputs).values()),
        "requests_per_variant": sum(default_outputs.values()),
        "default_unique_sequences": len(default_outputs),
        "candidate_unique_sequences": len(candidate_outputs),
        "dominant_sequences": {
            "default": {
                "count": default_count,
                "token_ids": list(default_dominant),
            },
            "candidate": {
                "count": candidate_count,
                "token_ids": list(candidate_dominant),
            },
        },
        "dominant_first_divergence": _first_divergence(
            default_dominant, candidate_dominant
        ),
    }


def _graph_log_excerpt(path: Path) -> list[str]:
    lines = path.read_text(errors="replace").splitlines()
    keep = (
        "CUDAGraph Config Settings",
        "CUDAGraph Stats",
        "Unpadded Tokens",
        "Capture sizes:",
        "Runtime Mode",
        "Available KV cache memory:",
        "CUDA graph pool memory:",
        "Graph capturing finished",
        " | ",
    )
    return [line for line in lines if any(marker in line for marker in keep)][-200:]


def _spec_decode_metrics(base_url: str) -> dict[str, int]:
    status, payload = _request("GET", f"{base_url}/metrics")
    if status != 200:
        raise RuntimeError(f"metrics request failed ({status})")
    counters = {
        "drafts": 0,
        "draft_tokens": 0,
        "accepted_tokens": 0,
        "verified_tokens": 0,
    }
    metric_names = {
        "vllm:spec_decode_num_drafts_total": "drafts",
        "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
        "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
        "vllm:spec_decode_num_verified_tokens_total": "verified_tokens",
    }
    for raw_line in payload.decode().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        name = parts[0].split("{", 1)[0]
        if counter := metric_names.get(name):
            counters[counter] += int(float(parts[1]))
    if counters["drafts"] <= 0 or counters["draft_tokens"] <= 0:
        raise RuntimeError("speculative decoding produced no draft work")
    return counters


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
    started = time.monotonic()
    try:
        startup_seconds = server.start()
        warmup = _run_level(server, 2, rounds=1)
        levels = [_run_level(server, level) for level in CONCURRENCY_LEVELS]
        time.sleep(2)
        return {
            "variant": variant,
            "command": server.command,
            "startup_seconds": startup_seconds,
            "warmup": warmup,
            "levels": levels,
            "spec_decode_metrics": _spec_decode_metrics(server.base_url),
            "peak_gpu_process_memory_mib": max(memory_samples, default=None),
            "elapsed_seconds": time.monotonic() - started,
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
    timeout=45 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def validate(order: str = "default,buffered") -> dict[str, Any]:
    """Run both variants sequentially in one paid GPU allocation."""
    variants = order.split(",")
    if sorted(variants) != sorted(VARIANT_CAPTURE_SIZES):
        raise ValueError("order must contain default,buffered exactly once")
    if not MODEL_DIR.exists():
        raise RuntimeError("model is not staged; run the stage entrypoint first")
    marker = MODEL_DIR / ".plan-buffer-model.json"
    expected_model = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if not marker.exists() or json.loads(marker.read_text()) != expected_model:
        raise RuntimeError("the staged model marker is absent or does not match")

    gpu_rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()
    if len(gpu_rows) != 1 or gpu_rows[0].strip() != "NVIDIA L4":
        raise RuntimeError(f"expected exactly one NVIDIA L4, received: {gpu_rows}")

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
        "measurement_rounds": MEASUREMENT_ROUNDS,
        "variant_capture_sizes": VARIANT_CAPTURE_SIZES,
        "runtime_build_commit": os.environ.get("VLLM_BUILD_COMMIT"),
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
        comparisons = []
        for default, candidate in zip(
            by_name["default"]["levels"], by_name["buffered"]["levels"]
        ):
            comparisons.append(
                {
                    "concurrency": default["concurrency"],
                    "throughput_ratio_candidate_over_default": (
                        candidate["median_output_tokens_per_second"]
                        / default["median_output_tokens_per_second"]
                    ),
                    "p50_latency_ratio_candidate_over_default": (
                        candidate["latency_seconds"]["median_of_round_p50"]
                        / default["latency_seconds"]["median_of_round_p50"]
                    ),
                    "outputs": _compare_outputs(default, candidate),
                }
            )
        default_peak = by_name["default"]["peak_gpu_process_memory_mib"]
        candidate_peak = by_name["buffered"]["peak_gpu_process_memory_mib"]
        memory_difference = (
            candidate_peak - default_peak
            if default_peak is not None and candidate_peak is not None
            else None
        )
        evidence["comparison"] = {
            "levels": comparisons,
            "peak_memory_difference_mib": memory_difference,
            "exact_output_match_all_levels": all(
                comparison["outputs"]["exact_multiset_match"]
                for comparison in comparisons
            ),
        }
        evidence["result"] = "completed"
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


@app.function(
    image=image,
    volumes={
        MODEL_MOUNT: model_volume,
        CACHE_MOUNT: cache_volume,
        RESULTS_MOUNT: results_volume,
    },
    timeout=45 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def profile_forward() -> dict[str, Any]:
    """Profile exact speculative target-forward shapes on one L4."""
    if not MODEL_DIR.exists():
        raise RuntimeError("model is not staged; run the stage entrypoint first")

    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,compute_cap,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if len(gpu.splitlines()) != 1 or not gpu.startswith("NVIDIA L4,"):
        raise RuntimeError(f"expected exactly one NVIDIA L4, received: {gpu}")

    run_id = (
        "forward-trace-"
        + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        + "-"
        + uuid.uuid4().hex[:8]
    )
    run_dir = RESULTS_MOUNT / run_id
    profile_dir = run_dir / "profiles"
    output_path = run_dir / "forward.json"
    log_path = run_dir / "forward.log"
    manifest_path = run_dir / "manifest.json"
    run_dir.mkdir(parents=True)

    speculative = {
        "method": "ngram",
        "num_speculative_tokens": 7,
        "prompt_lookup_min": 1,
        "prompt_lookup_max": 7,
    }
    command = [
        "vllm",
        "bench",
        "forward",
        "--model",
        str(MODEL_DIR),
        "--revision",
        MODEL_REVISION,
        "--dtype",
        "bfloat16",
        "--load-format",
        "auto",
        "--generation-config",
        "vllm",
        "--max-model-len",
        "4096",
        "--max-num-seqs",
        "64",
        "--max-num-batched-tokens",
        "4096",
        "--speculative-config",
        json.dumps(speculative, separators=(",", ":")),
        "--exclude-drafter",
        "--exclude-sampler",
        "--kv-len-jitter",
        "0",
        "--iters",
        "20",
        "--samples",
        "5",
        "--profile-dir",
        str(profile_dir),
        "--output-json",
        str(output_path),
    ]
    for count in TRACE_REQUEST_COUNTS:
        shape = f"{count}*8@520:7" if count > 1 else "8@520:7"
        command.extend(["--case", f"requests-{count}={shape}"])

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "image": os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE),
        "runtime_build_commit": os.environ.get("VLLM_BUILD_COMMIT"),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "gpu": gpu,
        "request_counts": TRACE_REQUEST_COUNTS,
        "query_length": 8,
        "kv_length": 520,
        "draft_tokens": 7,
        "command": command,
        "result": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    started = time.monotonic()
    try:
        with log_path.open("w") as log:
            subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        manifest.update(
            result="completed",
            elapsed_seconds=time.monotonic() - started,
            output_json=str(output_path),
            profile_dir=str(profile_dir),
        )
        return manifest
    except BaseException as error:
        manifest.update(
            result="failed",
            elapsed_seconds=time.monotonic() - started,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        with contextlib.suppress(Exception):
            cache_volume.commit()
        results_volume.commit()


@app.local_entrypoint()
def stage() -> None:
    if "@sha256:" not in REGISTRY_IMAGE:
        raise RuntimeError("VLLM_IMAGE must be pinned by digest")
    print(json.dumps(stage_model.remote(), indent=2))


@app.local_entrypoint()
def main(gpu: str = "L4", order: str = "default,buffered") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError(
            "GPU allocation is locked; explicit user approval is required"
        )
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits only one L4")
    if "@sha256:" not in REGISTRY_IMAGE:
        raise RuntimeError("VLLM_IMAGE must be pinned by digest")
    result = validate.with_options(gpu=gpu).remote(order)
    print(json.dumps(result, indent=2))


@app.local_entrypoint()
def trace(gpu: str = "L4") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError(
            "GPU allocation is locked; explicit user approval is required"
        )
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits only one L4")
    if "@sha256:" not in REGISTRY_IMAGE:
        raise RuntimeError("VLLM_IMAGE must be pinned by digest")
    result = profile_forward.with_options(gpu=gpu).remote()
    print(json.dumps(result, indent=2))
