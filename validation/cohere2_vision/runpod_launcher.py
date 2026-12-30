# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch one bounded Cohere2 Vision validation Pod and remove it afterward."""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

GPU_ID = "NVIDIA B300 SXM6 AC"
MODES = {"inference", "inference-smoke", "ppl-smoke", "ppl-full"}
PRODUCT = "1e46d0344ab2c5d07a9b3f6896dbbeb6b8f119bb"
REVISION = "e1016a8105950a626e7dd91b0a3030f7ae522411"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"


def cli(*args: str, timeout: int = 45) -> str:
    result = subprocess.run(
        ["runpodctl", *args], capture_output=True, text=True, timeout=timeout
    )
    if result.returncode:
        raise RuntimeError(f"runpodctl {' '.join(args[:2])}: {result.stderr}")
    return result.stdout


def check_inputs(mode: str) -> tuple[str, str, str, int]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(sorted(MODES))}")
    if os.environ.get("VLLM_RUNPOD_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires VLLM_RUNPOD_GPU_APPROVED=1")
    if mode.startswith("ppl-") and os.environ.get("VLLM_PPL_REVIEWER_REQUESTED") != "1":
        raise RuntimeError("PPL requires VLLM_PPL_REVIEWER_REQUESTED=1")
    image = os.environ["VLLM_IMAGE"]
    if not image.startswith("ghcr.io/tryambak2019/vllm-cohere2-vision@sha256:"):
        raise ValueError("VLLM_IMAGE must be the immutable GHCR image digest")
    if len(image.rsplit(":", 1)[1]) != 64 or any(
        char not in "0123456789abcdef" for char in image.rsplit(":", 1)[1]
    ):
        raise ValueError("invalid GHCR digest")
    provenance = json.loads(Path(os.environ["VLLM_PROVENANCE"]).read_text())
    scorer = Path(__file__).with_name("production_ppl.py")
    expected = {
        "image": image,
        "product_commit": PRODUCT,
        "model_revision": REVISION,
        "dataset_revision": DATASET_REVISION,
        "cuda_architecture": "10.3",
        "scorer_sha256": hashlib.sha256(scorer.read_bytes()).hexdigest(),
    }
    if any(provenance.get(key) != value for key, value in expected.items()):
        raise RuntimeError("B300 image provenance does not match this checkout")
    data_center = os.environ["RUNPOD_DATA_CENTER_ID"]
    volume_id = os.environ["RUNPOD_NETWORK_VOLUME_ID"]
    maximum = int(os.environ.get("RUNPOD_MAX_SECONDS", "28800"))
    if not 900 <= maximum <= 28800:
        raise ValueError("RUNPOD_MAX_SECONDS must be between 900 and 28800")
    return image, data_center, volume_id, maximum


def check_capacity(data_center: str, volume_id: str) -> None:
    volume = json.loads(cli("network-volume", "get", volume_id))
    if volume.get("dataCenterId") != data_center:
        raise RuntimeError("network volume is not in the selected data center")
    gpus = json.loads(cli("gpu", "list", "--include-unavailable"))
    gpu = next((item for item in gpus if item.get("gpuId") == GPU_ID), None)
    if not gpu or not gpu.get("secureCloud"):
        raise RuntimeError("B300 is not listed in Secure Cloud")
    stock = next(
        (
            item.get("stockStatus")
            for item in gpu.get("dataCenterAvailability", [])
            if item.get("dataCenterId") == data_center
        ),
        None,
    )
    if stock not in {"Low", "Medium", "High"}:
        raise RuntimeError("no listed B300 stock in the volume data center")


def find_pod(name: str) -> str | None:
    pods = json.loads(cli("pod", "list", "--all", "--name", name))
    return next((pod["id"] for pod in pods if pod.get("name") == name), None)


def remove_pod(pod_id: str) -> None:
    for attempt in range(3):
        try:
            cli("pod", "delete", pod_id)
            break
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(2)
    for _ in range(6):
        result = subprocess.run(
            ["runpodctl", "pod", "get", pod_id],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            try:
                if json.loads(result.stderr).get("code") == "not_found":
                    return
            except json.JSONDecodeError:
                pass
        time.sleep(2)
    raise RuntimeError(f"could not verify deletion of Pod {pod_id}")


def watch_pod(pod_id: str, deadline: float, log_path: Path) -> int:
    seen = set()
    log_errors = 0
    while time.monotonic() < deadline:
        try:
            lines = cli(
                "pod",
                "logs",
                pod_id,
                "--tail",
                "5000",
                "--source",
                "both",
                "--max-wait",
                "3s",
                timeout=20,
            )
            with log_path.open("a") as output:
                for raw in lines.splitlines():
                    item = json.loads(raw)
                    identity = (item.get("ts"), item.get("source"), item.get("line"))
                    if identity in seen:
                        continue
                    seen.add(identity)
                    output.write(raw + "\n")
                    line = item.get("line", "")
                    if item.get("source") == "container" and line.startswith(
                        "COHERE_RUNPOD_EXIT="
                    ):
                        return int(line.partition("=")[2])
            log_errors = 0
        except (RuntimeError, ValueError) as exc:
            log_errors += 1
            if log_errors >= 3:
                raise RuntimeError("could not read Pod logs three times") from exc
        pod = json.loads(cli("pod", "get", pod_id))
        if pod.get("runtimeStatus") in {"error", "terminated", "stopped"}:
            raise RuntimeError("Pod stopped without a validation exit record")
        time.sleep(10)
    raise TimeoutError("Runpod validation exceeded its whole-Pod time limit")


def launch(mode: str) -> int:
    image, data_center, volume_id, maximum = check_inputs(mode)
    check_capacity(data_center, volume_id)
    name = f"cohere-b300-{uuid.uuid4().hex[:12]}"
    log_dir = Path(os.environ["RUNPOD_LOG_DIR"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.jsonl"
    pod_id = None
    started = time.monotonic()
    old_handlers = {
        signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)
    }

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    for signum in old_handlers:
        signal.signal(signum, interrupt)
    print(f"Runpod attempt {name}; log: {log_path}", flush=True)
    try:
        arguments = [
            "pod",
            "create",
            "--name",
            name,
            "--image",
            image,
            "--gpu-id",
            GPU_ID,
            "--gpu-count",
            "1",
            "--cloud-type",
            "SECURE",
            "--data-center-ids",
            data_center,
            "--network-volume-id",
            volume_id,
            "--volume-mount-path",
            "/validation",
            "--container-disk-in-gb",
            "100",
            "--min-cuda-version",
            "13.2",
            "--ssh=false",
            "--docker-args",
            f"python3 /validation/runpod_worker.py {mode}",
            "--env",
            json.dumps(
                {
                    "VLLM_IMAGE": image,
                    "VLLM_RUNPOD_GPU_APPROVED": "1",
                    "VLLM_PPL_REVIEWER_REQUESTED": os.environ.get(
                        "VLLM_PPL_REVIEWER_REQUESTED", "0"
                    ),
                }
            ),
        ]
        try:
            pod_id = json.loads(cli(*arguments, timeout=90))["id"]
        except (RuntimeError, ValueError, KeyError):
            for _ in range(3):
                pod_id = find_pod(name)
                if pod_id:
                    break
                time.sleep(2)
            raise
        print(f"Created Runpod Pod {pod_id}; maximum {maximum} seconds", flush=True)
        return watch_pod(pod_id, started + maximum, log_path)
    finally:
        for signum in old_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            if pod_id:
                try:
                    remove_pod(pod_id)
                    print(f"Deleted Runpod Pod {pod_id}", flush=True)
                except Exception as exc:
                    print(
                        f"URGENT: Pod {pod_id} may still be billing: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    raise
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


if __name__ == "__main__":
    sys.exit(launch(sys.argv[1]))
