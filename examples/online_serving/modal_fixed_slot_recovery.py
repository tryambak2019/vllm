# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the fixed-slot rank-replacement validation on two Modal GPUs.

The GPU function pulls the image produced by
``.github/workflows/fixed-slot-modal-image.yml``. Model download is a separate
CPU-only step, so paid GPU time is used only for server startup and validation.

Examples::

    export VLLM_IMAGE=ghcr.io/<owner>/vllm-fixed-slot-recovery:<sha>
    modal run examples/online_serving/modal_fixed_slot_recovery.py::stage
    modal run examples/online_serving/modal_fixed_slot_recovery.py::main

Use ``--gpu B200:2`` with ``main`` to repeat the same validation on Blackwell.
The image is compiled for both SM90 (H100/H200) and SM100 (B200).
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

import modal

APP_NAME = "vllm-fixed-slot-recovery"
DEFAULT_IMAGE = "ghcr.io/tryambak2019/vllm-fixed-slot-recovery:fixed-slot-dev"
MODEL_ID = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
MODEL_REVISION = "ec052fda178e241c7c443468d2fa1db6618996be"
MODEL_MOUNT = Path("/models")
MODEL_DIR = MODEL_MOUNT / "qwen1.5-moe-a2.7b-chat"
RESULTS_MOUNT = Path("/results")
MODAL_TRANSPORT_ENV = {
    # Modal exposes eth0 through the kernel but hides /sys/class/net. Pin UCX
    # to TCP so NIXL does not depend on sysfs-based device discovery.
    "UCX_NET_DEVICES": "eth0",
    "UCX_TLS": "tcp,cuda_copy,cuda_ipc,self",
    "NIXL_UCX_TLS": "tcp,cuda_copy,cuda_ipc,self",
    "NCCL_IB_DISABLE": "1",
    "NCCL_SOCKET_IFNAME": "eth0",
    "GLOO_SOCKET_IFNAME": "eth0",
}

REGISTRY_IMAGE = os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE)
image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=[
        (
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python '
            '&& ln -sf "$(command -v pip3)" /usr/local/bin/pip'
        ),
        "ENV VLLM_MODAL_WRAPPER_VERSION=2",
        "ENTRYPOINT []",
        "CMD []",
    ],
).env({"VLLM_IMAGE": REGISTRY_IMAGE})
model_volume = modal.Volume.from_name(
    "vllm-fixed-slot-models", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-fixed-slot-results", create_if_missing=True, version=2
)
app = modal.App(APP_NAME)


class _FatalWaitError(RuntimeError):
    """A condition that polling cannot recover from."""


def _request(
    method: str,
    url: str,
    *,
    body: dict[str, Any] | None = None,
    timeout: float = 10,
) -> tuple[int, dict[str, Any]]:
    """Issue one JSON request without adding a dependency to the image."""
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read()
            if not payload:
                return response.status, {}
            return response.status, json.loads(payload)
    except urllib.error.HTTPError as error:
        payload = error.read()
        with contextlib.suppress(json.JSONDecodeError):
            return error.code, json.loads(payload)
        return error.code, {"detail": payload.decode(errors="replace")}


def _wait_for(
    description: str,
    predicate,
    *,
    timeout: float,
    interval: float = 1,
) -> Any:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            value = predicate()
            if value:
                return value
        except _FatalWaitError:
            raise
        except Exception as error:
            last_error = error
        time.sleep(interval)
    detail = f"; last error: {last_error}" if last_error else ""
    raise TimeoutError(f"Timed out waiting for {description}{detail}")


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
    """Pin the model snapshot on CPU-backed storage before GPU allocation."""
    from huggingface_hub import snapshot_download

    marker = MODEL_DIR / ".fixed-slot-model.json"
    expected = {"model": MODEL_ID, "revision": MODEL_REVISION}
    if marker.exists() and json.loads(marker.read_text()) == expected:
        return {**expected, "path": str(MODEL_DIR), "cached": True}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=MODEL_DIR,
    )
    marker.write_text(json.dumps(expected, indent=2) + "\n")
    model_volume.commit()
    return {**expected, "path": str(MODEL_DIR), "cached": False}


class _Server:
    def __init__(self, rank: int, run_dir: Path, num_experts: int) -> None:
        self.rank = rank
        self.run_dir = run_dir
        self.num_experts = num_experts
        self.process: subprocess.Popen[str] | None = None
        self.log_handle = None
        self.log_path: Path | None = None
        self.command: list[str] = []
        self.replacement = False
        self.started_at: str | None = None

    @property
    def port(self) -> int:
        return 8000 + self.rank

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, *, replacement: bool = False) -> None:
        suffix = "replacement" if replacement else "initial"
        self.replacement = replacement
        self.log_path = self.run_dir / f"rank-{self.rank}-{suffix}.log"
        self.log_handle = self.log_path.open("w")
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
            "--data-parallel-size",
            "2",
            "--data-parallel-rank",
            str(self.rank),
            "--data-parallel-size-local",
            "1",
            "--tensor-parallel-size",
            "1",
            "--enable-expert-parallel",
            "--all2all-backend",
            "nixl_ep",
            "--enable-fault-tolerance",
            "--enable-elastic-ep",
            "--elastic-ep-max-dp-size",
            "2",
            "--enable-eplb",
            "--eplb-config",
            json.dumps(
                {
                    "num_redundant_experts": self.num_experts,
                    # Modal does not expose /sys/class/net, so NIXL's UCX
                    # EPLB communicator cannot initialize there. PyNCCL keeps
                    # weight migration on the two local GPUs while nixl_ep
                    # remains the elastic token all-to-all backend.
                    "communicator": "pynccl",
                    "use_async": False,
                }
            ),
            "--enforce-eager",
            "--dtype",
            "bfloat16",
            "--max-model-len",
            "2048",
            "--max-num-seqs",
            "32",
            "--cpu-distributed-timeout-seconds",
            "30",
            "--fault-tolerance-config",
            '{"engine_recovery_timeout_sec":120}',
        ]
        env = os.environ.copy()
        env.update(MODAL_TRANSPORT_ENV)
        env["CUDA_VISIBLE_DEVICES"] = str(self.rank)
        env["PYTHONUNBUFFERED"] = "1"
        if replacement:
            env["VLLM_ELASTIC_EP_SCALE_UP_LAUNCH"] = "1"
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.process = subprocess.Popen(
            self.command,
            env=env,
            stdout=self.log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )

    def wait_ready(self, timeout: float = 900) -> None:
        def ready() -> bool:
            assert self.process is not None
            if self.process.poll() is not None:
                raise _FatalWaitError(
                    f"rank {self.rank} exited with {self.process.returncode}; "
                    f"log tail:\n{self.log_tail()}"
                )
            status, _ = _request("GET", f"{self.base_url}/health", timeout=3)
            return status == 200

        _wait_for(f"rank {self.rank} health", ready, timeout=timeout)

    def log_tail(self, lines: int = 200) -> str:
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.flush()
        if self.log_path is None or not self.log_path.exists():
            return ""
        return "\n".join(
            self.log_path.read_text(errors="replace").splitlines()[-lines:]
        )

    def snapshot(self, *, include_log_tail: bool = False) -> dict[str, Any]:
        snapshot: dict[str, Any] = {
            "rank": self.rank,
            "replacement": self.replacement,
            "started_at": self.started_at,
            "pid": self.process.pid if self.process is not None else None,
            "returncode": self.process.poll() if self.process is not None else None,
            "command": self.command,
            "environment": {
                "CUDA_VISIBLE_DEVICES": str(self.rank),
                "VLLM_ELASTIC_EP_SCALE_UP_LAUNCH": ("1" if self.replacement else None),
                **MODAL_TRANSPORT_ENV,
            },
            "log_path": str(self.log_path) if self.log_path is not None else None,
        }
        if include_log_tail:
            snapshot["log_tail"] = self.log_tail()
        return snapshot

    def _close_log(self) -> None:
        if self.log_handle is not None and not self.log_handle.closed:
            self.log_handle.close()

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=30)
        self._close_log()

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.process.wait(timeout=30)
            if self.process.poll() is None:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=10)
        self._close_log()


def _completion(server: _Server) -> list[int]:
    status, body = _request(
        "POST",
        f"{server.base_url}/v1/completions",
        body={
            "model": MODEL_ID,
            "prompt": "The capital of France is",
            "max_tokens": 16,
            "temperature": 0,
            "seed": 7,
            "return_token_ids": True,
        },
        timeout=60,
    )
    if status != 200:
        raise RuntimeError(f"completion failed ({status}): {body}")
    return body["choices"][0]["token_ids"]


def _ft_status(server: _Server) -> dict[str, Any]:
    if server.process is not None and server.process.poll() is not None:
        raise _FatalWaitError(
            f"rank {server.rank} exited with {server.process.returncode}; "
            f"log tail:\n{server.log_tail()}"
        )
    status, body = _request(
        "GET", f"{server.base_url}/v1/fault_tolerance/status", timeout=5
    )
    if status != 200:
        raise RuntimeError(f"FT status failed ({status}): {body}")
    return body["engines"][0]


def _package_version(name: str) -> str:
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        return importlib.metadata.version(name)
    return "not-installed"


def _command_output(command: list[str]) -> str:
    try:
        return subprocess.check_output(
            command, text=True, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable: {type(error).__name__}: {error}"


@app.function(
    image=image,
    gpu="H100:2",
    volumes={
        MODEL_MOUNT: model_volume.with_mount_options(read_only=True),
        RESULTS_MOUNT: results_volume,
    },
    timeout=45 * 60,
    startup_timeout=15 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def validate_fixed_slot_replacement() -> dict[str, Any]:
    """Kill DP rank 1, scale down, restore slot 1, and prove token parity."""
    if not (MODEL_DIR / ".fixed-slot-model.json").exists():
        raise RuntimeError("Model is not staged; run the stage entrypoint first")

    config = json.loads((MODEL_DIR / "config.json").read_text())
    num_experts = config.get("num_experts") or config.get("num_local_experts")
    if not isinstance(num_experts, int) or num_experts <= 0:
        raise RuntimeError("Could not determine the model's logical expert count")

    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    evidence_path = run_dir / "evidence.json"
    started = time.monotonic()
    evidence: dict[str, Any] = {
        "run_id": run_id,
        "image": os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "num_experts": num_experts,
        "runtime": {
            "python": sys.version,
            "vllm": _package_version("vllm"),
            "torch": _package_version("torch"),
            "nixl": _package_version("nixl"),
        },
        "gpu": {
            "inventory": _command_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,uuid,compute_cap,memory.total,driver_version",
                    "--format=csv,noheader",
                ]
            ).splitlines(),
            "topology": _command_output(["nvidia-smi", "topo", "-m"]),
        },
        "timeline": [],
    }
    rank0 = _Server(0, run_dir, num_experts)
    rank1 = _Server(1, run_dir, num_experts)
    replacement: _Server | None = None
    stop_driver: threading.Event | None = None
    driver: threading.Thread | None = None

    def persist(event: str, **details: Any) -> None:
        servers = [rank0, rank1]
        if replacement is not None:
            servers.append(replacement)
        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "event": event,
            **details,
        }
        evidence["timeline"].append(record)
        evidence["servers"] = [server.snapshot() for server in servers]
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True), flush=True)

    try:
        persist("run_started")
        rank0.start()
        rank1.start()
        persist("initial_servers_started")
        rank0.wait_ready()
        persist("rank_ready", rank=0)
        rank1.wait_ready()
        persist("rank_ready", rank=1)
        baseline_tokens = _completion(rank1)
        evidence["baseline_token_ids"] = baseline_tokens
        persist("baseline_completion", token_ids=baseline_tokens)

        rank1.kill()
        persist("rank_killed", rank=1, returncode=rank1.process.returncode)

        stop_driver = threading.Event()
        driver_stats: dict[str, Any] = {"requests": 0, "errors": []}

        def drive_survivor() -> None:
            while not stop_driver.is_set():
                try:
                    _completion(rank0)
                    driver_stats["requests"] += 1
                except Exception as error:
                    driver_stats["errors"].append(f"{type(error).__name__}: {error}")
                    driver_stats["errors"] = driver_stats["errors"][-20:]
                time.sleep(0.2)

        driver = threading.Thread(target=drive_survivor, daemon=True)
        driver.start()
        faulted = _wait_for(
            "rank 0 to detect rank 1 failure",
            lambda: (
                status
                if (status := _ft_status(rank0)).get("status") == "unhealthy"
                else None
            ),
            timeout=90,
        )
        stop_driver.set()
        driver.join(timeout=5)
        evidence["fault_status"] = faulted
        evidence["survivor_driver"] = driver_stats
        persist("fault_detected", status=faulted)

        recovery_id = f"scale-down-{uuid.uuid4().hex}"
        scale_down_request = {
            "instruction": "scale_down",
            "params": {"removed_dp_ranks": [1]},
            "request_id": recovery_id,
        }
        status, body = _request(
            "POST",
            f"{rank0.base_url}/v1/fault_tolerance/apply",
            body=scale_down_request,
        )
        evidence["scale_down"] = {
            "request": scale_down_request,
            "status": status,
            "response": body,
        }
        persist("scale_down_requested", status=status, response=body)
        if status != 202:
            raise RuntimeError(f"scale_down failed ({status}): {body}")
        recovered_status = _wait_for(
            "rank 0 scale-down recovery",
            lambda: (
                result
                if (result := _ft_status(rank0)).get("status") == "healthy"
                else None
            ),
            timeout=120,
        )
        evidence["survivor_token_ids"] = _completion(rank0)
        persist(
            "scale_down_completed",
            status=recovered_status,
            token_ids=evidence["survivor_token_ids"],
        )

        operation_id = f"replace-rank-1-{uuid.uuid4().hex}"
        replacement_result: dict[str, Any] = {}
        replacement_request = {
            "replacement_data_parallel_ranks": [1],
            "operation_id": operation_id,
            "drain_timeout": 120,
        }

        def request_replacement() -> None:
            try:
                status_code, response = _request(
                    "POST",
                    f"{rank0.base_url}/replace_elastic_ep",
                    body=replacement_request,
                    timeout=900,
                )
                replacement_result.update(status=status_code, body=response)
            except BaseException as error:
                replacement_result.update(
                    error=f"{type(error).__name__}: {error}",
                    traceback=traceback.format_exc(),
                )

        replace_thread = threading.Thread(target=request_replacement, daemon=True)
        replace_thread.start()
        persist("replacement_requested", request=replacement_request)
        time.sleep(2)
        if not replace_thread.is_alive():
            raise RuntimeError(
                f"replacement request finished before launch: {replacement_result}"
            )

        replacement = _Server(1, run_dir, num_experts)
        replacement.start(replacement=True)
        persist("replacement_server_started", rank=1)
        replace_thread.join(timeout=900)
        if replace_thread.is_alive():
            raise TimeoutError("fixed-slot replacement request did not finish")
        evidence["replacement_response"] = replacement_result
        persist("replacement_response", response=replacement_result)
        if replacement_result.get("status") != 200:
            raise RuntimeError(f"replacement failed: {replacement_result}")
        replacement.wait_ready(timeout=120)
        persist("replacement_rank_ready", rank=1)
        restored_tokens = _completion(replacement)
        if restored_tokens != baseline_tokens:
            raise AssertionError(
                "replacement token IDs differ from baseline: "
                f"{restored_tokens} != {baseline_tokens}"
            )
        persist("token_parity_verified", token_ids=restored_tokens)

        duplicate_request = {
            "replacement_data_parallel_ranks": [1],
            "operation_id": operation_id,
            "drain_timeout": 120,
        }
        duplicate_status, duplicate_body = _request(
            "POST",
            f"{rank0.base_url}/replace_elastic_ep",
            body=duplicate_request,
            timeout=30,
        )
        evidence["duplicate"] = {
            "request": duplicate_request,
            "status": duplicate_status,
            "response": duplicate_body,
        }
        persist("idempotency_checked", status=duplicate_status)
        if duplicate_status != 200:
            raise AssertionError(
                f"completed operation was not idempotent: {duplicate_body}"
            )

        invalid_request = {
            "replacement_data_parallel_ranks": [0],
            "operation_id": f"invalid-{uuid.uuid4().hex}",
        }
        invalid_status, invalid_body = _request(
            "POST",
            f"{rank0.base_url}/replace_elastic_ep",
            body=invalid_request,
            timeout=30,
        )
        evidence["invalid_replacement"] = {
            "request": invalid_request,
            "status": invalid_status,
            "response": invalid_body,
        }
        persist("invalid_replacement_checked", status=invalid_status)
        if invalid_status != 400:
            raise AssertionError(
                f"invalid interior replacement was not rejected: {invalid_body}"
            )
        if _completion(replacement) != baseline_tokens:
            raise AssertionError("service changed after invalid replacement request")

        evidence.update(
            operation_id=operation_id,
            replacement_response=replacement_result,
            restored_token_ids=restored_tokens,
            duplicate_response=duplicate_body,
            invalid_response=invalid_body,
            result="passed",
        )
        persist("validation_passed")
        return evidence
    except BaseException as error:
        evidence.update(
            result="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        persist("validation_failed", error=evidence["error"])
        raise
    finally:
        if stop_driver is not None:
            stop_driver.set()
        if driver is not None:
            driver.join(timeout=5)
        if replacement is not None:
            replacement.stop()
        rank1.stop()
        rank0.stop()
        servers = [rank0, rank1]
        if replacement is not None:
            servers.append(replacement)
        evidence["servers"] = [
            server.snapshot(include_log_tail=True) for server in servers
        ]
        evidence["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        evidence["elapsed_seconds"] = round(time.monotonic() - started, 3)
        evidence_path.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
        results_volume.commit()


@app.local_entrypoint()
def stage() -> None:
    print(json.dumps(stage_model.remote(), indent=2))


@app.local_entrypoint()
def main(gpu: str = "H100:2") -> None:
    # Dynamic configuration makes an H100-to-B200 rerun a one-argument change.
    result = validate_fixed_slot_replacement.with_options(gpu=gpu).remote()
    print(json.dumps(result, indent=2))
