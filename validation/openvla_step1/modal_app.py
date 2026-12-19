# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage pinned inputs and run the OpenVLA Step 1 comparison on Modal."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import traceback
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "vllm-openvla-step1"
DEFAULT_IMAGE = "ghcr.io/tryambak2019/vllm-openvla-step1:step1-dev"
MODEL_ID = "openvla/openvla-7b"
MODEL_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
DATASET_ID = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
MODEL_MOUNT = Path("/models")
MODEL_DIR = MODEL_MOUNT / "openvla-7b"
DATASET_MOUNT = Path("/dataset")
RESULTS_MOUNT = Path("/results")
STAGE_SCRIPT = Path("/opt/openvla-step1/stage_inputs.py")
PPL_SCRIPT = Path("/opt/openvla-step1/ppl_worker.py")
MAX_LOG_BYTES = 20 * 1024 * 1024
PPL_TOLERANCE = 0.01

REGISTRY_IMAGE = os.environ.get("VLLM_IMAGE", DEFAULT_IMAGE)
image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
    add_python="3.14",
    platform="linux/amd64",
).env({"VLLM_IMAGE": REGISTRY_IMAGE})
for local_name, remote_path in (
    ("stage_inputs.py", STAGE_SCRIPT),
    ("ppl_worker.py", PPL_SCRIPT),
):
    image = image.add_local_file(
        Path(__file__).with_name(local_name), str(remote_path), copy=True
    )
model_volume = modal.Volume.from_name(
    "vllm-openvla-step1-models", create_if_missing=True, version=2
)
dataset_volume = modal.Volume.from_name(
    "vllm-openvla-step1-dataset", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-openvla-step1-results", create_if_missing=True, version=2
)
app = modal.App(APP_NAME)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _subprocess_env(*, offline: bool) -> dict[str, str]:
    sensitive = (
        "TOKEN",
        "SECRET",
        "PASSWORD",
        "AUTHORIZATION",
        "API_KEY",
        "ACCESS_KEY",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(fragment in key.upper() for fragment in sensitive)
    }
    if offline:
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    else:
        env.pop("HF_HUB_OFFLINE", None)
        env.pop("TRANSFORMERS_OFFLINE", None)
    return env


@app.function(
    image=image,
    volumes={MODEL_MOUNT: model_volume, DATASET_MOUNT: dataset_volume},
    timeout=2 * 60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def stage_inputs() -> dict[str, Any]:
    """Download immutable public snapshots and export the fixed 60 cases."""
    model_marker = MODEL_DIR / ".openvla-step1-model.json"
    data_marker = DATASET_MOUNT / ".openvla-step1-dataset.json"
    expected_model = {"repo_id": MODEL_ID, "revision": MODEL_REVISION}
    expected_data = {
        "repo_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "samples": 60,
    }
    if (
        model_marker.exists()
        and data_marker.exists()
        and json.loads(model_marker.read_text()) == expected_model
        and json.loads(data_marker.read_text()) == expected_data
        and (DATASET_MOUNT / "cases.json").exists()
    ):
        return {"model": expected_model, "dataset": expected_data, "cached": True}

    subprocess.run(
        ["/usr/bin/python3", "/opt/openvla-step1/download_inputs.py"],
        check=True,
        env=_subprocess_env(offline=False),
        timeout=100 * 60,
    )
    output = subprocess.run(
        ["/opt/openvla-stage/bin/python", str(STAGE_SCRIPT)],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=False),
        text=True,
        timeout=10 * 60,
    )
    if output.returncode:
        detail = _redact((output.stdout + output.stderr)[-4000:])
        raise RuntimeError(f"input staging failed ({output.returncode}):\n{detail}")
    result = json.loads(output.stdout.splitlines()[-1])
    model_volume.commit()
    dataset_volume.commit()
    return {**result, "cached": False}


def _redact(text: str) -> str:
    sensitive = ("authorization", "hf_token", "token", "secret", "password")
    lowered = text.lower()
    for fragment in sensitive:
        offset = 0
        while (start := lowered.find(fragment, offset)) >= 0:
            end = start + len(fragment)
            if end < len(text) and text[end] in "=: ":
                return "[REDACTED]\n" if text.endswith("\n") else "[REDACTED]"
            offset = end
    for scheme in ("https://", "http://"):
        offset = 0
        while (url_start := text.find(scheme, offset)) >= 0:
            query_start = text.find("?", url_start)
            url_end = min(
                (
                    end
                    for end in (text.find(" ", url_start), text.find("\n", url_start))
                    if end >= 0
                ),
                default=len(text),
            )
            if query_start < 0 or query_start >= url_end:
                offset = url_end
                continue
            text = text[:query_start] + "?[REDACTED]" + text[url_end:]
            offset = query_start + len("?[REDACTED]")
    return text


def _run_logged(
    command: list[str], log_path: Path, timeout: int, env: dict[str, str]
) -> dict[str, Any]:
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        text=True,
        errors="replace",
        bufsize=1,
    )
    state: dict[str, Any] = {"written": 0, "truncated": False, "tail": []}

    def drain() -> None:
        assert process.stdout is not None
        with log_path.open("w") as log:
            for raw_line in process.stdout:
                line = _redact(raw_line)
                state["tail"] = (state["tail"] + [line.rstrip()])[-80:]
                encoded = line.encode(errors="replace")
                if state["written"] + len(encoded) <= MAX_LOG_BYTES:
                    log.write(line)
                    state["written"] += len(encoded)
                else:
                    state["truncated"] = True

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    timed_out = False
    try:
        returncode = process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        returncode = process.wait()
    reader.join(timeout=30)
    return {
        "command": command,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": log_path.name,
        "log_bytes": state["written"],
        "log_truncated": state["truncated"],
        "log_tail": state["tail"],
    }


def _classify(error: BaseException, commands: list[dict[str, Any]]) -> str:
    text = (
        str(error)
        + "\n"
        + "\n".join(
            line for command in commands for line in command.get("log_tail", [])
        )
    ).lower()
    if "out of memory" in text or "cuda oom" in text:
        return "gpu_out_of_memory"
    if "no space left" in text:
        return "storage_exhausted"
    if "timed out" in text or any(item.get("timed_out") for item in commands):
        return "timeout"
    if "digest mismatch" in text or "revision" in text:
        return "artifact_integrity"
    return "execution_error"


@app.function(
    image=image,
    volumes={
        MODEL_MOUNT: model_volume,
        DATASET_MOUNT: dataset_volume,
        RESULTS_MOUNT: results_volume,
    },
    timeout=2 * 60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    block_network=True,
)
def validate() -> dict[str, Any]:
    """Run vLLM and the isolated HF reference sequentially on one L40S."""
    if "@sha256:" not in REGISTRY_IMAGE:
        raise ValueError("VLLM_IMAGE must be an immutable registry digest")
    for marker, expected in (
        (
            MODEL_DIR / ".openvla-step1-model.json",
            {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        ),
        (
            DATASET_MOUNT / ".openvla-step1-dataset.json",
            {"repo_id": DATASET_ID, "revision": DATASET_REVISION, "samples": 60},
        ),
    ):
        if not marker.exists() or json.loads(marker.read_text()) != expected:
            raise RuntimeError(f"missing or stale staged input: {marker}")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    commands: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "error",
        "image": REGISTRY_IMAGE,
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {"repo_id": DATASET_ID, "revision": DATASET_REVISION},
        "gpu": "L40S",
        "tolerance": PPL_TOLERANCE,
    }
    try:
        inventory = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        _write_json(run_dir / "config.json", {**summary, "gpu_inventory": inventory})
        env = _subprocess_env(offline=True)
        env.update(
            {
                "PYTHONUNBUFFERED": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        common = [
            "/opt/openvla-step1/ppl_worker.py",
            "--model-dir",
            str(MODEL_DIR),
            "--dataset-dir",
            str(DATASET_MOUNT),
        ]
        for engine, python in (
            ("vllm", "/usr/bin/python3"),
            ("hf", "/opt/openvla-reference/bin/python"),
        ):
            result_path = run_dir / f"{engine}.json"
            command = [
                python,
                *common,
                "--engine",
                engine,
                "--output",
                str(result_path),
            ]
            command_env = env.copy()
            if engine == "vllm":
                command_env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
            command_result = _run_logged(
                command, run_dir / f"{engine}.log", 50 * 60, command_env
            )
            commands.append(command_result)
            if command_result["returncode"] != 0 or not result_path.exists():
                raise RuntimeError(f"{engine} worker failed")

        vllm_result = json.loads((run_dir / "vllm.json").read_text())
        hf_result = json.loads((run_dir / "hf.json").read_text())
        if vllm_result["cases_sha256"] != hf_result["cases_sha256"]:
            raise RuntimeError("workers used different case manifests")
        difference = (vllm_result["ppl"] - hf_result["ppl"]) / hf_result["ppl"]
        comparison = {
            "vllm_ppl": vllm_result["ppl"],
            "hf_ppl": hf_result["ppl"],
            "relative_difference": difference,
            "absolute_relative_difference": abs(difference),
            "tolerance": PPL_TOLERANCE,
            "within_tolerance": abs(difference) < PPL_TOLERANCE,
            "vllm_tokens": vllm_result["n_tokens"],
            "hf_tokens": hf_result["n_tokens"],
        }
        _write_json(run_dir / "comparison.json", comparison)
        summary.update(
            {
                "status": "pass" if comparison["within_tolerance"] else "mismatch",
                "comparison": comparison,
                "commands": commands,
            }
        )
        if not comparison["within_tolerance"]:
            _write_json(
                run_dir / "rca.json",
                {
                    "classification": "ppl_mismatch",
                    "reason": "flag-off vLLM differs from the pinned HF reference",
                    "next_checks": [
                        "compare token counts and prompt tokenization",
                        "compare per-token logprobs around inserted image tokens",
                        "compare fused vision features before projector input",
                    ],
                },
            )
    except BaseException as error:
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
                "commands": commands,
            }
        )
        _write_json(
            run_dir / "rca.json",
            {
                "classification": _classify(error, commands),
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
                "traceback": _redact(traceback.format_exc()),
                "command_log_tails": [item.get("log_tail", []) for item in commands],
            },
        )
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_json(RESULTS_MOUNT / "latest.json", {"run_id": run_id})
        results_volume.commit()
    return summary


@app.local_entrypoint()
def stage() -> None:
    print(json.dumps(stage_inputs.remote(), indent=2, sort_keys=True))


@app.local_entrypoint()
def main(gpu: str = "L40S") -> None:
    if gpu != "L40S":
        raise ValueError("Step 1 is intentionally limited to one L40S")
    result = validate.with_options(gpu=gpu).remote()
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise RuntimeError(f"validation status is {result['status']}")
