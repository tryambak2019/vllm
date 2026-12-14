# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate PR #72884 with an exact-commit, single-variable GPU A/B."""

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

APP_NAME = "vllm-pr-72884-cudagraph-exec-reuse"
EXPECTED_SOURCE_SHA = os.environ.get(
    "VLLM_EXPECTED_SOURCE_SHA",
    "04b887f78cbe9a21eb9ced73c1341f4abe70bbe6",
)
REGISTRY_IMAGE = os.environ.get(
    "VLLM_IMAGE", "ghcr.io/tryambak2019/vllm-pr-72884:unresolved"
)
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
HARNESS_SHA = os.environ.get("VLLM_VALIDATION_HARNESS_SHA", "unrecorded")
MODAL_APP_SHA256 = os.environ.get("VLLM_MODAL_APP_SHA256", "unrecorded")
MODEL_MOUNT = Path("/models")
MODEL_DIR = MODEL_MOUNT / "qwen2.5-3b-instruct"
CACHE_MOUNT = Path("/compile-cache")
RESULTS_MOUNT = Path("/results")
GPU_RATE_USD_PER_SECOND = 0.000206
CPU_RATE_USD_PER_CORE_SECOND = 0.0000131
MEMORY_RATE_USD_PER_GIB_SECOND = 0.00000222
HOST_CPUS = 4.0
HOST_MEMORY_MIB = 32 * 1024
GPU_SCRIPT = Path(__file__).with_name("cudagraph_exec_reuse_gpu.py")
SCIENCE_SCRIPT = Path(__file__).with_name("cudagraph_exec_reuse_science.py")
RAW_CUDA_SOURCE = Path(__file__).with_name("cudagraph_exec_update_raw.cu")
APP_SCRIPT_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
CAPTURE_REQUEST_SIZES = [1, 2, 4, 8, 16, 32, 64]
PREFILL_CAPTURE_TOKEN_SIZES = [8, 16, 32, 64, 128, 256]
NUM_SPECULATIVE_TOKENS = 7
DECODE_QUERY_TOKENS = 1 + NUM_SPECULATIVE_TOKENS
PRIMARY_MODE = "FULL_DECODE_ONLY"
SMOKE_MODES = ("FULL", "FULL_AND_PIECEWISE")
ABBA = ("baseline", "candidate", "candidate", "baseline")
VARIANT_REUSE = {"baseline": False, "candidate": True}


def _is_lower_hex(value: str, length: int) -> bool:
    return len(value) == length and all(char in "0123456789abcdef" for char in value)


if not _is_lower_hex(EXPECTED_SOURCE_SHA, 40):
    raise ValueError("VLLM_EXPECTED_SOURCE_SHA must be an exact commit")

image = (
    modal.Image.from_registry(
        REGISTRY_IMAGE,
        setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
        add_python="3.14",
        platform="linux/amd64",
    )
    .env(
        {
            "VLLM_IMAGE": REGISTRY_IMAGE,
            "VLLM_EXPECTED_SOURCE_SHA": EXPECTED_SOURCE_SHA,
            "VLLM_VALIDATION_HARNESS_SHA": HARNESS_SHA,
            "VLLM_MODAL_APP_SHA256": MODAL_APP_SHA256,
            "VLLM_CACHE_ROOT": str(
                CACHE_MOUNT / "l4" / EXPECTED_SOURCE_SHA / MODEL_REVISION
            ),
        }
    )
    .add_local_file(
        str(RAW_CUDA_SOURCE),
        "/opt/vllm-validation/cudagraph_exec_update_raw.cu",
        copy=True,
    )
    .run_commands(
        "nvcc -O2 -std=c++17 "
        "/opt/vllm-validation/cudagraph_exec_update_raw.cu "
        "-o /opt/vllm-validation/cudagraph_exec_update_raw"
    )
    .add_local_file(
        str(SCIENCE_SCRIPT), "/opt/vllm-validation/cudagraph_exec_reuse_science.py"
    )
    .add_local_file(str(GPU_SCRIPT), "/opt/vllm-validation/pool_gpu.py")
)
model_volume = modal.Volume.from_name(
    "vllm-plan-buffer-models", create_if_missing=True, version=2
)
cache_volume = modal.Volume.from_name(
    "vllm-pr-72884-compile-cache", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-pr-72884-results", create_if_missing=True, version=2
)
app = modal.App(APP_NAME)


def _request(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 60,
) -> tuple[int, bytes]:
    request = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _assert_exact_build() -> dict[str, str]:
    code = (
        "import json,os,torch,vllm; "
        "from vllm.config import CompilationConfig; "
        "from vllm.v1.worker.gpu.cudagraph_exec_pool import "
        "FullCUDAGraphExecPool; "
        "c=CompilationConfig(cudagraph_exec_reuse=True); "
        "assert c.cudagraph_exec_reuse; "
        "print(json.dumps({'build_commit':os.environ.get('VLLM_BUILD_COMMIT'),"
        "'torch':torch.__version__,'torch_cuda':torch.version.cuda,"
        "'vllm':vllm.__version__,'pool':FullCUDAGraphExecPool.__name__}))"
    )
    result = json.loads(
        subprocess.check_output(["/usr/bin/python3", "-c", code], text=True)
    )
    if result["build_commit"] != EXPECTED_SOURCE_SHA:
        raise RuntimeError(
            f"image commit {result['build_commit']!r} != {EXPECTED_SOURCE_SHA}"
        )
    return result


def _assert_harness_provenance() -> None:
    if not _is_lower_hex(HARNESS_SHA, 40):
        raise RuntimeError("VLLM_VALIDATION_HARNESS_SHA must be an exact commit")
    if not _is_lower_hex(MODAL_APP_SHA256, 64):
        raise RuntimeError("VLLM_MODAL_APP_SHA256 must be an exact SHA-256")
    if MODAL_APP_SHA256 != APP_SCRIPT_SHA256:
        raise RuntimeError("submitted Modal app does not match VLLM_MODAL_APP_SHA256")


def _assert_image_pin() -> None:
    image, separator, digest = REGISTRY_IMAGE.rpartition("@sha256:")
    if not image or not separator or not _is_lower_hex(digest, 64):
        raise RuntimeError("VLLM_IMAGE must be pinned by a complete SHA-256 digest")


@app.function(
    image=image,
    timeout=5 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def preflight_image() -> dict[str, Any]:
    """Verify the immutable image and required PR APIs without a GPU."""
    _assert_harness_provenance()
    return {
        "runtime": _assert_exact_build(),
        "image": REGISTRY_IMAGE,
        "expected_source_sha": EXPECTED_SOURCE_SHA,
        "harness_sha": HARNESS_SHA,
        "modal_app_sha256": MODAL_APP_SHA256,
        "gpu_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/pool_gpu.py").read_bytes()
        ).hexdigest(),
        "science_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_reuse_science.py").read_bytes()
        ).hexdigest(),
        "raw_cuda_binary_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_update_raw").read_bytes()
        ).hexdigest(),
        "raw_cuda_source_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_update_raw.cu").read_bytes()
        ).hexdigest(),
    }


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
    """Download the pinned model on CPU-backed storage."""
    expected = {"model": MODEL_ID, "revision": MODEL_REVISION}
    marker = MODEL_DIR / ".pr-72884-model.json"
    if marker.exists() and json.loads(marker.read_text()) == expected:
        return {**expected, "cached": True, "path": str(MODEL_DIR)}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    code = (
        "from vllm.transformers_utils.repo_utils import hf_api; import sys; "
        "hf_api().snapshot_download(repo_id=sys.argv[1], revision=sys.argv[2], "
        "local_dir=sys.argv[3])"
    )
    subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            code,
            MODEL_ID,
            MODEL_REVISION,
            str(MODEL_DIR),
        ],
        check=True,
    )
    marker.write_text(json.dumps(expected, indent=2) + "\n")
    model_volume.commit()
    return {**expected, "cached": False, "path": str(MODEL_DIR)}


class Server:
    def __init__(self, name: str, mode: str, reuse: bool, run_dir: Path) -> None:
        self.name = name
        self.mode = mode
        self.reuse = reuse
        self.port = 8000
        self.log_path = run_dir / f"{name}.log"
        self.log_handle = None
        self.process: subprocess.Popen[str] | None = None
        config = {
            "cudagraph_mode": mode,
            "cudagraph_exec_reuse": reuse,
            "decode_cudagraph_capture_request_sizes": CAPTURE_REQUEST_SIZES,
            "prefill_cudagraph_capture_token_sizes": PREFILL_CAPTURE_TOKEN_SIZES,
        }
        speculative = {
            "method": "ngram",
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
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
            "--enable-sleep-mode",
            "--speculative-config",
            json.dumps(speculative, separators=(",", ":")),
            "--compilation-config",
            json.dumps(config, separators=(",", ":")),
            "--cudagraph-metrics",
        ]

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> float:
        self.log_handle = self.log_path.open("w")
        started = time.monotonic()
        self.process = subprocess.Popen(
            self.command,
            env={
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "VLLM_GPU_SYNC_CHECK": "error",
                "VLLM_LOG_STATS_INTERVAL": "2",
                "VLLM_SERVER_DEV_MODE": "1",
                "VLLM_USE_FLASHINFER_SAMPLER": "0",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            },
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        deadline = time.monotonic() + 240
        last_error = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"{self.name} exited with {self.process.returncode}:\n"
                    + self.log_tail()
                )
            try:
                status, _ = _request("GET", f"{self.base_url}/health", timeout=3)
                if status == 200:
                    return time.monotonic() - started
            except Exception as error:
                last_error = f"{type(error).__name__}: {error}"
            time.sleep(1)
        raise TimeoutError(f"{self.name} readiness timed out: {last_error}")

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=15)
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.close()

    def log_tail(self, lines: int = 120) -> str:
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.flush()
        if not self.log_path.exists():
            return ""
        return "\n".join(
            self.log_path.read_text(errors="replace").splitlines()[-lines:]
        )

    def graph_evidence(self) -> dict[str, Any]:
        expected = f"- Mode: {self.mode}"
        deadline = time.monotonic() + 5
        lines = []
        while time.monotonic() < deadline:
            if self.log_handle is not None and not self.log_handle.closed:
                self.log_handle.flush()
            lines = self.log_path.read_text(errors="replace").splitlines()
            if any(expected in line for line in lines) and any(
                "Runtime Mode" in line for line in lines
            ):
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(f"{self.name} did not report mode {self.mode}")
        markers = (
            "CUDAGraph Config Settings",
            "CUDAGraph Stats",
            "- Mode:",
            "- Capture sizes:",
            "Runtime Mode",
            "CUDA graph pool memory",
            "Graph capturing finished",
        )
        aggregated: dict[tuple[int, int, int, str], int] = {}
        for line in lines:
            if "|" not in line:
                continue
            cells = [cell.strip() for cell in line[line.index("|") :].split("|")[1:-1]]
            if len(cells) != 5 or cells[3] not in {"FULL", "PIECEWISE", "NONE"}:
                continue
            try:
                key = (int(cells[0]), int(cells[1]), int(cells[2]), cells[3])
                count = int(cells[4])
            except ValueError:
                continue
            aggregated[key] = aggregated.get(key, 0) + count
        if not aggregated:
            raise RuntimeError(f"{self.name} did not report CUDA graph metric rows")
        rows = [
            {
                "unpadded_tokens": key[0],
                "padded_tokens": key[1],
                "num_paddings": key[2],
                "runtime_mode": key[3],
                "count": count,
            }
            for key, count in sorted(aggregated.items())
        ]
        return {
            "settings": [
                line for line in lines if any(marker in line for marker in markers)
            ][-200:],
            "rows": rows,
        }


def _one_completion(base_url: str, request_id: int) -> tuple[int, list[int]]:
    repeats = 12 + request_id % 29
    prompt = (" red blue green yellow" * repeats) + f" request {request_id} red blue"
    body = {
        "model": MODEL_ID,
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0,
        "seed": 17,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    status, payload = _request(
        "POST", f"{base_url}/v1/completions", body=body, timeout=120
    )
    if status != 200:
        raise RuntimeError(
            f"request {request_id} failed ({status}): {payload.decode()}"
        )
    response = json.loads(payload)
    tokens = response["choices"][0].get("token_ids")
    if not isinstance(tokens, list) or len(tokens) != 8:
        raise RuntimeError(f"request {request_id} returned invalid token IDs")
    return request_id, tokens


def _correctness_sequence(base_url: str, *, smoke: bool = False) -> dict[str, Any]:
    waves = (1, 4) if smoke else (1, 64, 2, 31, 8, 63, 4, 16, 1)
    outputs: dict[int, list[int]] = {}
    next_id = 0
    for width in waves:
        ids = list(range(next_id, next_id + width))
        next_id += width
        barrier = threading.Barrier(width)

        def run(
            request_id: int, wave_barrier: threading.Barrier = barrier
        ) -> tuple[int, list[int]]:
            wave_barrier.wait(timeout=30)
            return _one_completion(base_url, request_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=width) as executor:
            for request_id, tokens in executor.map(run, ids):
                outputs[request_id] = tokens
    serialized = json.dumps(outputs, sort_keys=True, separators=(",", ":")).encode()
    return {
        "waves": list(waves),
        "requests": len(outputs),
        "outputs": outputs,
        "sha256": hashlib.sha256(serialized).hexdigest(),
    }


def _exact_prefill_sequence(base_url: str) -> dict[str, Any]:
    outputs: dict[int, list[int]] = {}
    for size in PREFILL_CAPTURE_TOKEN_SIZES:
        prompt = [100 + (index % 997) for index in range(size)]
        body = {
            "model": MODEL_ID,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "seed": 17,
            "ignore_eos": True,
            "return_token_ids": True,
            "cache_salt": hashlib.sha256(f"pr-72884-{size}".encode()).hexdigest(),
        }
        status, payload = _request(
            "POST", f"{base_url}/v1/completions", body=body, timeout=120
        )
        if status != 200:
            raise RuntimeError(
                f"exact prefill {size} failed ({status}): {payload.decode()}"
            )
        response = json.loads(payload)
        prompt_tokens = response.get("usage", {}).get("prompt_tokens")
        tokens = response["choices"][0].get("token_ids")
        if prompt_tokens != size or not isinstance(tokens, list) or len(tokens) != 1:
            raise RuntimeError(
                f"exact prefill {size} returned prompt_tokens={prompt_tokens}, "
                f"token_ids={tokens!r}"
            )
        outputs[size] = tokens
    serialized = json.dumps(outputs, sort_keys=True, separators=(",", ":")).encode()
    return {
        "token_sizes": PREFILL_CAPTURE_TOKEN_SIZES,
        "outputs": outputs,
        "sha256": hashlib.sha256(serialized).hexdigest(),
    }


def _assert_graph_coverage(
    mode: str,
    graph_evidence: dict[str, Any],
    decode_request_sizes: list[int],
) -> None:
    rows = graph_evidence["rows"]
    full_sizes = {row["padded_tokens"] for row in rows if row["runtime_mode"] == "FULL"}
    expected_decode = {size * DECODE_QUERY_TOKENS for size in decode_request_sizes}
    if missing := expected_decode - full_sizes:
        raise RuntimeError(
            f"decode CUDA graph shapes were not observed: {sorted(missing)}"
        )
    if mode == "FULL_DECODE_ONLY":
        return
    prefill_mode = "FULL" if mode == "FULL" else "PIECEWISE"
    observed_prefill = {
        row["padded_tokens"] for row in rows if row["runtime_mode"] == prefill_mode
    }
    if missing := set(PREFILL_CAPTURE_TOKEN_SIZES) - observed_prefill:
        raise RuntimeError(
            f"{prefill_mode} prefill shapes were not observed: {sorted(missing)}"
        )


def _spec_metrics(base_url: str) -> dict[str, int]:
    status, payload = _request("GET", f"{base_url}/metrics")
    if status != 200:
        raise RuntimeError(f"metrics request failed ({status})")
    wanted = {
        "vllm:spec_decode_num_drafts_total": "drafts",
        "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
        "vllm:spec_decode_num_accepted_tokens_total": "accepted_tokens",
    }
    result = {name: 0 for name in wanted.values()}
    for raw_line in payload.decode().splitlines():
        parts = raw_line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        key = wanted.get(parts[0].split("{", 1)[0])
        if key:
            result[key] += int(float(parts[1]))
    if min(result.values()) <= 0:
        raise RuntimeError(
            f"speculative decoding did not perform accepted work: {result}"
        )
    return result


def _process_memory_mib() -> int:
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return sum(int(row) for row in rows.splitlines() if row.strip())


def _sleep_wake(base_url: str, expected_hash: str) -> dict[str, Any]:
    status, payload = _request("POST", f"{base_url}/sleep?level=1", timeout=120)
    if status != 200:
        raise RuntimeError(f"sleep failed ({status}): {payload.decode()}")
    status, payload = _request("POST", f"{base_url}/wake_up", timeout=120)
    if status != 200:
        raise RuntimeError(f"wake_up failed ({status}): {payload.decode()}")
    after = _correctness_sequence(base_url, smoke=True)
    if after["sha256"] != expected_hash:
        raise RuntimeError("outputs changed across sleep/wake")
    return {"level": 1, "exact_output_match": True, "after": after}


def _bench(server: Server, run_dir: Path) -> dict[str, Any]:
    filename = f"{server.name}-bench.json"
    command = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "openai",
        "--base-url",
        server.base_url,
        "--endpoint",
        "/v1/completions",
        "--model",
        MODEL_ID,
        "--tokenizer",
        str(MODEL_DIR),
        "--dataset-name",
        "random",
        "--random-input-len",
        "256",
        "--random-output-len",
        "32",
        "--random-range-ratio",
        "0.5",
        "--num-prompts",
        "96",
        "--max-concurrency",
        "32",
        "--seed",
        "17",
        "--ignore-eos",
        "--num-warmups",
        "8",
        "--percentile-metrics",
        "ttft,tpot,e2el",
        "--metric-percentiles",
        "50,99",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        str(run_dir),
        "--result-filename",
        filename,
        "--disable-tqdm",
    ]
    with (run_dir / f"{server.name}-bench.log").open("w") as log:
        subprocess.run(
            command,
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=180,
        )
    result = json.loads((run_dir / filename).read_text())
    if result.get("completed") != 96 or result.get("failed") != 0:
        raise RuntimeError(
            f"{server.name} benchmark was incomplete: "
            f"completed={result.get('completed')}, failed={result.get('failed')}"
        )
    return {"command": command, "result": result}


def _summarize_abba(runs: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = (
        "request_throughput",
        "output_throughput",
        "median_ttft_ms",
        "p99_ttft_ms",
        "median_tpot_ms",
        "p99_tpot_ms",
        "median_e2el_ms",
        "p99_e2el_ms",
    )
    summary: dict[str, Any] = {}
    for metric in metrics:
        values = {
            variant: [
                run["benchmark"]["result"][metric]
                for run in runs
                if run["variant"] == variant
            ]
            for variant in VARIANT_REUSE
        }
        medians = {
            variant: statistics.median(samples) for variant, samples in values.items()
        }
        baseline = medians["baseline"]
        summary[metric] = {
            "samples": values,
            "median": medians,
            "candidate_delta_percent": (
                100 * (medians["candidate"] - baseline) / baseline
            ),
        }
    for metric in ("startup_seconds", "steady_process_memory_mib"):
        values = {
            variant: [run[metric] for run in runs if run["variant"] == variant]
            for variant in VARIANT_REUSE
        }
        summary[metric] = {
            "samples": values,
            "median": {
                variant: statistics.median(samples)
                for variant, samples in values.items()
            },
        }
    return summary


def _run_server_case(
    name: str,
    variant: str,
    mode: str,
    run_dir: Path,
    *,
    benchmark: bool,
    verify_graphs: bool = True,
) -> dict[str, Any]:
    server = Server(name, mode, VARIANT_REUSE[variant], run_dir)
    try:
        startup = server.start()
        memory = []
        for _ in range(5):
            memory.append(_process_memory_mib())
            time.sleep(0.2)
        correctness = _correctness_sequence(server.base_url, smoke=not benchmark)
        exact_prefill = _exact_prefill_sequence(server.base_url)
        bench = _bench(server, run_dir) if benchmark else None
        lifecycle = None
        if name == "1-candidate":
            subset = {key: correctness["outputs"][key] for key in range(5)}
            subset_hash = hashlib.sha256(
                json.dumps(subset, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            lifecycle = _sleep_wake(server.base_url, subset_hash)
        spec_metrics = _spec_metrics(server.base_url)
        graph_evidence = server.graph_evidence()
        if verify_graphs:
            decode_sizes = CAPTURE_REQUEST_SIZES if benchmark else [1, 4]
            _assert_graph_coverage(mode, graph_evidence, decode_sizes)
        return {
            "name": name,
            "variant": variant,
            "mode": mode,
            "reuse": VARIANT_REUSE[variant],
            "command": server.command,
            "startup_seconds": startup,
            "steady_process_memory_mib": statistics.median(memory),
            "correctness": correctness,
            "exact_prefill": exact_prefill,
            "sleep_wake": lifecycle,
            "benchmark": bench,
            "spec_decode_metrics": spec_metrics,
            "cudagraph_evidence": graph_evidence,
        }
    finally:
        server.stop()


def _run_gpu_script(arguments: list[str], log: Any) -> dict[str, Any]:
    output = Path(arguments[arguments.index("--output") + 1])
    subprocess.run(
        ["/usr/bin/python3", "/opt/vllm-validation/pool_gpu.py", *arguments],
        check=True,
        stdout=log,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    return json.loads(output.read_text())


def _gpu_hardware() -> dict[str, Any]:
    gpu_row = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    rows = gpu_row.splitlines()
    fields = [field.strip() for field in rows[0].split(",")] if len(rows) == 1 else []
    if len(fields) != 4:
        raise RuntimeError(f"expected exactly one parseable GPU, received: {gpu_row}")
    name, compute_capability, memory_mib_text, driver_version = fields
    memory_mib = int(memory_mib_text)
    if name != "NVIDIA L4" or compute_capability != "8.9" or memory_mib < 22_000:
        raise RuntimeError(
            "expected one NVIDIA L4 with SM 8.9 and at least 22000 MiB, "
            f"received: {gpu_row}"
        )
    return {
        "name": name,
        "compute_capability": compute_capability,
        "memory_mib": memory_mib,
        "driver_version": driver_version,
    }


@app.function(
    image=image,
    volumes={RESULTS_MOUNT: results_volume},
    timeout=5 * 60,
    cpu=2.0,
    memory=4096,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def diagnose_lifetime() -> dict[str, Any]:
    """Run only the bounded executable-update lifetime matrix."""
    _assert_harness_provenance()
    started = time.monotonic()
    run_id = "pr-72884-diagnostic-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_id += "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    evidence: dict[str, Any] = {
        "result": "running",
        "run_id": run_id,
        "image": REGISTRY_IMAGE,
        "expected_source_sha": EXPECTED_SOURCE_SHA,
        "harness_sha": HARNESS_SHA,
        "modal_app_sha256": MODAL_APP_SHA256,
        "gpu_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/pool_gpu.py").read_bytes()
        ).hexdigest(),
        "runtime": _assert_exact_build(),
        "hardware": _gpu_hardware(),
        "host_resources": {"physical_cpu_cores": 2.0, "memory_mib": 4096},
    }
    try:
        with (run_dir / "diagnostic.log").open("w") as log:
            evidence["diagnostic"] = _run_gpu_script(
                ["diagnose", "--output", str(run_dir / "diagnostic.json")], log
            )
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
        evidence["gpu_cost_upper_estimate_usd"] = (
            evidence["elapsed_seconds"] * GPU_RATE_USD_PER_SECOND
        )
        evidence["reserved_total_cost_upper_estimate_usd"] = evidence[
            "elapsed_seconds"
        ] * (
            GPU_RATE_USD_PER_SECOND
            + 2.0 * CPU_RATE_USD_PER_CORE_SECOND
            + 4 * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()


@app.function(
    image=image,
    volumes={RESULTS_MOUNT: results_volume},
    timeout=5 * 60,
    cpu=2.0,
    memory=4096,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def isolate_update_layers() -> dict[str, Any]:
    """Locate the first failing CUDA graph update/launch integration layer."""
    _assert_harness_provenance()
    started = time.monotonic()
    run_id = "pr-72884-isolation-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_id += "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    evidence: dict[str, Any] = {
        "result": "running",
        "run_id": run_id,
        "image": REGISTRY_IMAGE,
        "expected_source_sha": EXPECTED_SOURCE_SHA,
        "harness_sha": HARNESS_SHA,
        "modal_app_sha256": MODAL_APP_SHA256,
        "gpu_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/pool_gpu.py").read_bytes()
        ).hexdigest(),
        "raw_cuda_binary_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_update_raw").read_bytes()
        ).hexdigest(),
        "raw_cuda_source_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_update_raw.cu").read_bytes()
        ).hexdigest(),
        "runtime": _assert_exact_build(),
        "hardware": _gpu_hardware(),
        "host_resources": {"physical_cpu_cores": 2.0, "memory_mib": 4096},
    }
    try:
        with (run_dir / "isolation.log").open("w") as log:
            evidence["isolation"] = _run_gpu_script(
                ["isolate", "--output", str(run_dir / "isolation.json")], log
            )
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
        evidence["gpu_cost_upper_estimate_usd"] = (
            evidence["elapsed_seconds"] * GPU_RATE_USD_PER_SECOND
        )
        evidence["reserved_total_cost_upper_estimate_usd"] = evidence[
            "elapsed_seconds"
        ] * (
            GPU_RATE_USD_PER_SECOND
            + 2.0 * CPU_RATE_USD_PER_CORE_SECOND
            + 4 * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()


@app.function(
    image=image,
    volumes={RESULTS_MOUNT: results_volume},
    timeout=5 * 60,
    cpu=2.0,
    memory=4096,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def resolve_science() -> dict[str, Any]:
    """Run the fail-closed eight-arm executable-reuse science matrix."""
    _assert_harness_provenance()
    started = time.monotonic()
    run_id = "pr-72884-science-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_id += "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    evidence: dict[str, Any] = {
        "result": "running",
        "run_id": run_id,
        "image": REGISTRY_IMAGE,
        "expected_source_sha": EXPECTED_SOURCE_SHA,
        "harness_sha": HARNESS_SHA,
        "modal_app_sha256": MODAL_APP_SHA256,
        "gpu_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/pool_gpu.py").read_bytes()
        ).hexdigest(),
        "science_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/cudagraph_exec_reuse_science.py").read_bytes()
        ).hexdigest(),
        "runtime": _assert_exact_build(),
        "hardware": _gpu_hardware(),
        "host_resources": {"physical_cpu_cores": 2.0, "memory_mib": 4096},
    }
    try:
        with (run_dir / "science.log").open("w") as log:
            evidence["science"] = _run_gpu_script(
                ["science", "--output", str(run_dir / "science.json")], log
            )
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
        evidence["gpu_cost_upper_estimate_usd"] = (
            evidence["elapsed_seconds"] * GPU_RATE_USD_PER_SECOND
        )
        evidence["reserved_total_cost_upper_estimate_usd"] = evidence[
            "elapsed_seconds"
        ] * (
            GPU_RATE_USD_PER_SECOND
            + 2.0 * CPU_RATE_USD_PER_CORE_SECOND
            + 4 * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()


@app.function(
    image=image,
    volumes={
        MODEL_MOUNT: model_volume,
        CACHE_MOUNT: cache_volume,
        RESULTS_MOUNT: results_volume,
    },
    timeout=30 * 60,
    cpu=HOST_CPUS,
    memory=HOST_MEMORY_MIB,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def validate() -> dict[str, Any]:
    """Run component, memory, mode and serving validation on one GPU."""
    _assert_harness_provenance()
    runtime = _assert_exact_build()
    marker = MODEL_DIR / ".pr-72884-model.json"
    expected_model = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if not marker.exists() or json.loads(marker.read_text()) != expected_model:
        raise RuntimeError("the exact model revision is not staged")
    hardware = _gpu_hardware()

    run_id = "pr-72884-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    run_id += "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    log_path = run_dir / "component.log"
    started = time.monotonic()
    evidence: dict[str, Any] = {
        "result": "running",
        "run_id": run_id,
        "image": REGISTRY_IMAGE,
        "expected_source_sha": EXPECTED_SOURCE_SHA,
        "harness_sha": HARNESS_SHA,
        "modal_app_sha256": MODAL_APP_SHA256,
        "runtime": runtime,
        "hardware": hardware,
        "model": expected_model,
        "gpu_script_sha256": hashlib.sha256(
            Path("/opt/vllm-validation/pool_gpu.py").read_bytes()
        ).hexdigest(),
        "capture_request_sizes": CAPTURE_REQUEST_SIZES,
        "prefill_capture_token_sizes": PREFILL_CAPTURE_TOKEN_SIZES,
        "primary_mode": PRIMARY_MODE,
        "abba": ABBA,
        "host_resources": {
            "physical_cpu_cores": HOST_CPUS,
            "memory_mib": HOST_MEMORY_MIB,
        },
        "acceptance_criteria": {
            "exact_output_match": True,
            "exact_prefill_output_match": True,
            "all_configured_graph_shapes_observed": True,
            "completed_benchmark_requests_per_run": 96,
            "failed_benchmark_requests_per_run": 0,
            "performance_interpretation": "directional; two samples per variant",
        },
        "server_runs": [],
    }

    def checkpoint() -> None:
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()

    checkpoint()
    try:
        with log_path.open("w") as log:
            evidence["pool"] = _run_gpu_script(
                ["pool", "--output", str(run_dir / "pool.json")], log
            )
            memory = []
            for index, mode in enumerate(
                ("baseline", "templates", "reuse", "reuse", "baseline")
            ):
                memory.append(
                    _run_gpu_script(
                        [
                            "memory",
                            "--mode",
                            mode,
                            "--output",
                            str(run_dir / f"memory-{index}-{mode}.json"),
                        ],
                        log,
                    )
                )
            evidence["component_memory"] = memory
        checkpoint()

        evidence["cache_prewarm"] = _run_server_case(
            "cache-prewarm",
            "baseline",
            PRIMARY_MODE,
            run_dir,
            benchmark=False,
            verify_graphs=False,
        )
        cache_volume.commit()
        checkpoint()

        for index, variant in enumerate(ABBA):
            result = _run_server_case(
                f"{index}-{variant}",
                variant,
                PRIMARY_MODE,
                run_dir,
                benchmark=True,
            )
            evidence["server_runs"].append(result)
            checkpoint()

        evidence["mode_smokes"] = []
        for mode in SMOKE_MODES:
            evidence["mode_smokes"].append(
                _run_server_case(
                    f"smoke-{mode.lower()}",
                    "candidate",
                    mode,
                    run_dir,
                    benchmark=False,
                )
            )
            checkpoint()
        hashes = {run["correctness"]["sha256"] for run in evidence["server_runs"]}
        if len(hashes) != 1:
            raise RuntimeError(f"baseline/candidate output mismatch: {hashes}")
        baseline_outputs = evidence["server_runs"][0]["correctness"]["outputs"]
        smoke_expected = {key: baseline_outputs[key] for key in range(5)}
        smoke_hash = hashlib.sha256(
            json.dumps(smoke_expected, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        smoke_hashes = {
            smoke["correctness"]["sha256"] for smoke in evidence["mode_smokes"]
        }
        if smoke_hashes != {smoke_hash}:
            raise RuntimeError(
                f"FULL-mode smoke outputs differ from baseline: {smoke_hashes}"
            )
        prefill_hashes = {
            run["exact_prefill"]["sha256"] for run in evidence["server_runs"]
        }
        prefill_hashes.update(
            smoke["exact_prefill"]["sha256"] for smoke in evidence["mode_smokes"]
        )
        if len(prefill_hashes) != 1:
            raise RuntimeError(
                f"exact prefill outputs differ across modes: {prefill_hashes}"
            )
        evidence["abba_summary"] = _summarize_abba(evidence["server_runs"])
        evidence["exact_output_match"] = True
        evidence["exact_prefill_output_match"] = True
        evidence["all_configured_graph_shapes_observed"] = True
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
        evidence["gpu_cost_upper_estimate_usd"] = (
            evidence["elapsed_seconds"] * GPU_RATE_USD_PER_SECOND
        )
        evidence["reserved_total_cost_upper_estimate_usd"] = evidence[
            "elapsed_seconds"
        ] * (
            GPU_RATE_USD_PER_SECOND
            + HOST_CPUS * CPU_RATE_USD_PER_CORE_SECOND
            + (HOST_MEMORY_MIB / 1024) * MEMORY_RATE_USD_PER_GIB_SECOND
        )
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        with contextlib.suppress(Exception):
            cache_volume.commit()
        results_volume.commit()


@app.local_entrypoint()
def preflight() -> None:
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(preflight_image.remote(), indent=2))


@app.local_entrypoint()
def stage() -> None:
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(stage_model.remote(), indent=2))


@app.local_entrypoint()
def main(gpu: str = "L4") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires explicit user approval")
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits exactly one L4")
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(validate.with_options(gpu=gpu).remote(), indent=2))


@app.local_entrypoint()
def diagnostic(gpu: str = "L4") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires explicit user approval")
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits exactly one L4")
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(diagnose_lifetime.with_options(gpu=gpu).remote(), indent=2))


@app.local_entrypoint()
def isolation(gpu: str = "L4") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires explicit user approval")
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits exactly one L4")
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(isolate_update_layers.with_options(gpu=gpu).remote(), indent=2))


@app.local_entrypoint()
def science(gpu: str = "L4") -> None:
    if os.environ.get("VLLM_MODAL_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires explicit user approval")
    if gpu != "L4":
        raise ValueError("this cost-bounded harness permits exactly one L4")
    _assert_image_pin()
    _assert_harness_provenance()
    print(json.dumps(resolve_science.with_options(gpu=gpu).remote(), indent=2))
