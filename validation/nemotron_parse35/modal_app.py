# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage immutable inputs and run Parse 3.5 validation on Modal."""

from __future__ import annotations

import hashlib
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

APP_NAME = "vllm-nemotron-parse35-validation"
MODEL_ID = "nvidia/Nemotron-3.5-Parse"
MODEL_REVISION = "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423"
DATASET_ID = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
MODEL_MOUNT = Path("/models")
MODEL_DIR = MODEL_MOUNT / "nemotron-3.5-parse"
HF_HOME = MODEL_MOUNT / "hf-cache"
DATASET_MOUNT = Path("/dataset")
ASSET_CACHE = DATASET_MOUNT / "assets"
RESULTS_MOUNT = Path("/results")
HARNESS_DIR = Path("/vllm-workspace/validation/nemotron_parse35")
PPL_WORKER = HARNESS_DIR / "ppl_worker.py"
GENERATION_TEST = "tests/models/multimodal/generation/test_nemotron_parse_35.py"
MAX_LOG_BYTES = 20 * 1024 * 1024
WORKER_TIMEOUT_SECONDS = 45 * 60
PPL_TOLERANCE = 0.01
EXPECTED_CUDA_VERSION = "13.2"
EXPECTED_GPU_CAPABILITY = [8, 9]
MIN_GPU_MEMORY_BYTES = 44 * 1024**3
MAX_STAGED_IMAGE_BYTES = 32 * 1024**2
MAX_STAGED_DATASET_BYTES = 512 * 1024**2

try:
    REGISTRY_IMAGE = os.environ["VLLM_IMAGE"]
    SOURCE_COMMIT = os.environ["VLLM_SOURCE_COMMIT"]
except KeyError as error:
    raise RuntimeError(
        "VLLM_IMAGE and VLLM_SOURCE_COMMIT must be set by run-modal.sh"
    ) from error


def _is_lower_hex(value: str, length: int) -> bool:
    return len(value) == length and all(char in "0123456789abcdef" for char in value)


image_name, separator, image_digest = REGISTRY_IMAGE.rpartition("@sha256:")
if not image_name or not separator or not _is_lower_hex(image_digest, 64):
    raise ValueError("VLLM_IMAGE must be an immutable registry digest")
if not _is_lower_hex(SOURCE_COMMIT, 40):
    raise ValueError("VLLM_SOURCE_COMMIT must be a full Git commit")

image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
    add_python="3.14",
    platform="linux/amd64",
).env(
    {
        "HF_HOME": str(HF_HOME),
        "VLLM_ASSETS_CACHE": str(ASSET_CACHE),
        "VLLM_IMAGE": REGISTRY_IMAGE,
        "VLLM_SOURCE_COMMIT": SOURCE_COMMIT,
        "VLLM_TEST_NEMOTRON_PARSE35_MODEL": str(MODEL_DIR),
    }
)
model_volume = modal.Volume.from_name(
    "vllm-parse35-models", create_if_missing=True, version=2
)
dataset_volume = modal.Volume.from_name(
    "vllm-parse35-dataset", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-parse35-results", create_if_missing=True, version=2
)
app = modal.App(APP_NAME)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
    env.update(
        {
            "HF_HOME": str(HF_HOME),
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ASSETS_CACHE": str(ASSET_CACHE),
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    offline_keys = ("HF_DATASETS_OFFLINE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
    if offline:
        env.update(dict.fromkeys(offline_keys, "1"))
    else:
        for key in offline_keys:
            env.pop(key, None)
    return env


def _redact(text: str) -> str:
    sensitive = ("authorization", "api_key", "hf_token", "password", "secret", "token")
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


def _run_logged(command: list[str], log_path: Path) -> dict[str, Any]:
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        cwd="/vllm-workspace",
        env=_subprocess_env(offline=True),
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
        returncode = process.wait(timeout=WORKER_TIMEOUT_SECONDS)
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


def _classify(result: dict[str, Any]) -> str:
    text = "\n".join(result.get("log_tail", [])).lower()
    if "out of memory" in text or "cuda oom" in text:
        return "gpu_out_of_memory"
    if "no space left" in text:
        return "storage_exhausted"
    if result.get("timed_out"):
        return "timeout"
    if "image digest mismatch" in text or "pinned inputs are not staged" in text:
        return "staged_input_integrity"
    if "device-normalize=" in text and "resolved to" in text:
        return "normalization_flag_contract"
    if "prompt logprobs" in text:
        return "prompt_logprob_contract"
    if "assertionerror" in text or "mismatch" in text:
        return "output_parity_mismatch"
    return "test_execution_error"


def _next_checks(classification: str) -> list[str]:
    checks = {
        "gpu_out_of_memory": [
            "confirm the L40S reports at least 44 GiB binary device memory",
            "inspect model and KV-cache allocations before changing the 0.7 budget",
        ],
        "normalization_flag_contract": [
            "inspect SupportsMultiModal.supports_mm_device_do_normalize",
            "confirm the requested flag reaches MultiModalConfig",
        ],
        "prompt_logprob_contract": [
            "compare expanded prompt token counts in flag-on and flag-off modes",
            "confirm only the leading image placeholder token is excluded",
        ],
        "output_parity_mismatch": [
            "compare raw uint8 and host-normalized patches before RADIO projection",
            "compare image_sizes and content_sizes for the first divergent page",
            "inspect the first divergent prompt logprob and generated token",
        ],
    }
    return checks.get(
        classification,
        [
            "confirm image, source, model, and dataset digests",
            "inspect the sanitized log tail before spending another GPU allocation",
        ],
    )


def _runtime_inventory() -> dict[str, Any]:
    output = subprocess.check_output(
        [
            "/usr/bin/python3",
            "-c",
            (
                "import importlib.metadata,json,torch;"
                "print(json.dumps({'cuda':torch.version.cuda,'packages':{"
                "n:importlib.metadata.version(n) for n in "
                "('datasets','pytest','torch','transformers','vllm')}}))"
            ),
        ],
        env=_subprocess_env(offline=True),
        text=True,
        timeout=30,
    )
    return json.loads(output)


def _gpu_compatibility() -> dict[str, Any]:
    output = subprocess.check_output(
        [
            "/usr/bin/python3",
            "-c",
            (
                "import json,torch;assert torch.cuda.is_available();"
                "p=torch.cuda.get_device_properties(0);"
                "print(json.dumps({'capability':list(torch.cuda.get_device_capability(0)),"
                "'cuda':torch.version.cuda,'memory_bytes':p.total_memory,'name':p.name}))"
            ),
        ],
        env=_subprocess_env(offline=True),
        text=True,
        timeout=30,
    )
    compatibility = json.loads(output)
    if (
        "L40S" not in compatibility["name"]
        or compatibility["capability"] != EXPECTED_GPU_CAPABILITY
        or compatibility["cuda"] != EXPECTED_CUDA_VERSION
        or compatibility["memory_bytes"] < MIN_GPU_MEMORY_BYTES
    ):
        raise RuntimeError(f"incompatible GPU runtime: {compatibility}")
    return compatibility


def _staging_marker() -> dict[str, Any]:
    model_marker = MODEL_DIR / ".parse35-model.json"
    dataset_marker = DATASET_MOUNT / ".parse35-dataset.json"
    cases = DATASET_MOUNT / "cases.json"
    if not all(path.exists() for path in (model_marker, dataset_marker, cases)):
        raise RuntimeError("pinned inputs are not staged")
    model = json.loads(model_marker.read_text())
    dataset = json.loads(dataset_marker.read_text())
    if (
        model.get("repo_id") != MODEL_ID
        or model.get("revision") != MODEL_REVISION
        or not model.get("remote_code_sha256")
    ):
        raise RuntimeError("staged model revision does not match the harness")
    actual_code = {
        path.name: _sha256(path) for path in sorted(MODEL_DIR.glob("hf_*.py"))
    }
    if actual_code != model["remote_code_sha256"]:
        raise RuntimeError("staged executable model files failed integrity checks")
    if (
        dataset.get("repo_id") != DATASET_ID
        or dataset.get("revision") != DATASET_REVISION
        or dataset.get("samples") != 60
        or dataset.get("cases_sha256") != _sha256(cases)
    ):
        raise RuntimeError("staged dataset marker does not match the harness")
    case_data = json.loads(cases.read_text())
    if not isinstance(case_data, list) or len(case_data) != 60:
        raise RuntimeError("staged case count does not match the harness")
    total_bytes = 0
    dataset_root = DATASET_MOUNT.resolve()
    for case in case_data:
        image = (DATASET_MOUNT / case["image"]).resolve()
        try:
            image.relative_to(dataset_root)
        except ValueError as error:
            raise RuntimeError("staged image path escapes the dataset root") from error
        size = image.stat().st_size
        if size > MAX_STAGED_IMAGE_BYTES:
            raise RuntimeError(f"staged image exceeds byte limit: {image.name}")
        total_bytes += size
        if _sha256(image) != case["image_sha256"]:
            raise RuntimeError(f"staged image failed integrity checks: {image.name}")
    if total_bytes > MAX_STAGED_DATASET_BYTES:
        raise RuntimeError("staged dataset exceeds its aggregate byte limit")
    asset = ASSET_CACHE / "vllm_public_assets" / "paper-11.png"
    if not asset.exists() or dataset.get("generation_asset_sha256") != _sha256(asset):
        raise RuntimeError("staged generation asset failed integrity checks")
    return {"model": model, "dataset": dataset}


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
    """Populate private Volumes from content-addressed public revisions."""
    try:
        return {**_staging_marker(), "cached": True}
    except RuntimeError:
        pass

    download = subprocess.run(
        ["/usr/bin/python3", str(HARNESS_DIR / "download_inputs.py")],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=False),
        text=True,
        timeout=100 * 60,
    )
    if download.returncode:
        detail = _redact((download.stdout + download.stderr)[-4000:])
        raise RuntimeError(f"input download failed ({download.returncode}):\n{detail}")
    stage = subprocess.run(
        ["/usr/bin/python3", str(HARNESS_DIR / "stage_inputs.py")],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=True),
        text=True,
        timeout=10 * 60,
    )
    if stage.returncode:
        detail = _redact((stage.stdout + stage.stderr)[-4000:])
        raise RuntimeError(
            f"input materialization failed ({stage.returncode}):\n{detail}"
        )

    asset = subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            (
                "from vllm.assets.image import ImageAsset;"
                "p=ImageAsset('paper-11').get_path('png');print(p)"
            ),
        ],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=False),
        text=True,
        timeout=5 * 60,
    )
    if asset.returncode:
        detail = _redact((asset.stdout + asset.stderr)[-4000:])
        raise RuntimeError(f"asset staging failed ({asset.returncode}):\n{detail}")
    dataset_marker_path = DATASET_MOUNT / ".parse35-dataset.json"
    dataset_marker = json.loads(dataset_marker_path.read_text())
    asset_path = ASSET_CACHE / "vllm_public_assets" / "paper-11.png"
    dataset_marker["generation_asset_sha256"] = _sha256(asset_path)
    _write_json(dataset_marker_path, dataset_marker)

    remote_code = {
        path.name: _sha256(path) for path in sorted(MODEL_DIR.glob("hf_*.py"))
    }
    if not remote_code:
        raise RuntimeError("pinned model snapshot contains no executable HF modules")
    model_marker = {
        "repo_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "remote_code_sha256": remote_code,
    }
    _write_json(MODEL_DIR / ".parse35-model.json", model_marker)
    marker = {**_staging_marker(), "cached": False}
    model_volume.commit()
    dataset_volume.commit()
    return marker


@app.function(
    image=image,
    volumes={MODEL_MOUNT: model_volume, DATASET_MOUNT: dataset_volume},
    timeout=20 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    block_network=True,
)
def verify_staged_inputs() -> dict[str, Any]:
    """Load pinned executable artifacts only after removing network access."""
    marker = _staging_marker()
    offline_probe = subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            (
                "from transformers import AutoConfig,AutoProcessor,AutoTokenizer;"
                f"p={str(MODEL_DIR)!r};"
                "AutoConfig.from_pretrained(p,trust_remote_code=True,local_files_only=True);"
                "AutoProcessor.from_pretrained(p,trust_remote_code=True,local_files_only=True);"
                "AutoTokenizer.from_pretrained(p,trust_remote_code=True,local_files_only=True)"
            ),
        ],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=True),
        text=True,
        timeout=5 * 60,
    )
    if offline_probe.returncode:
        detail = _redact((offline_probe.stdout + offline_probe.stderr)[-4000:])
        raise RuntimeError(
            f"offline model probe failed ({offline_probe.returncode}):\n{detail}"
        )
    collection = subprocess.run(
        [
            "/usr/bin/python3",
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            GENERATION_TEST,
        ],
        check=False,
        capture_output=True,
        cwd="/vllm-workspace",
        env=_subprocess_env(offline=True),
        text=True,
        timeout=5 * 60,
    )
    if collection.returncode or "1 test collected" not in collection.stdout:
        detail = _redact((collection.stdout + collection.stderr)[-4000:])
        raise RuntimeError(
            f"offline test collection failed ({collection.returncode}):\n{detail}"
        )
    return {
        **marker,
        "pytest_collection": "1 test collected",
        "runtime": _runtime_inventory(),
    }


def _new_run(
    kind: str, marker: dict[str, Any], gpu_name: str
) -> tuple[Path, dict[str, Any]]:
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    summary = {
        "schema_version": 1,
        "run_id": run_id,
        "kind": kind,
        "status": "error",
        "image": REGISTRY_IMAGE,
        "source_commit": SOURCE_COMMIT,
        "model": marker["model"],
        "dataset": marker["dataset"],
        "gpu_requested": gpu_name,
    }
    return run_dir, summary


def _record_failure(
    run_dir: Path, result: dict[str, Any], error: BaseException
) -> None:
    classification = _classify(result)
    error_text = str(error).lower()
    if "parity mismatch" in error_text or "generation parity" in error_text:
        classification = "output_parity_mismatch"
    elif "incompatible gpu runtime" in error_text:
        classification = "incompatible_gpu_runtime"
    elif "staged" in error_text and (
        "integrity" in error_text or "revision" in error_text
    ):
        classification = "staged_input_integrity"
    _write_json(
        run_dir / "rca.json",
        {
            "classification": classification,
            "error_type": type(error).__name__,
            "error": _redact(str(error)),
            "log_tail": result.get("log_tail", []),
            "next_checks": _next_checks(classification),
            "traceback": _redact(traceback.format_exc()),
        },
    )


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
def run_ppl(gpu_name: str) -> dict[str, Any]:
    """Run flag-off and flag-on PPL sequentially on one networkless L40S."""
    marker = _staging_marker()
    run_dir, summary = _new_run("ppl", marker, gpu_name)
    result: dict[str, Any] = {}
    try:
        config = {
            **summary,
            "gpu": _gpu_compatibility(),
            "runtime": _runtime_inventory(),
            "ppl_tolerance": PPL_TOLERANCE,
        }
        _write_json(run_dir / "config.json", config)
        reports = {}
        executions = {}
        for mode in ("false", "true"):
            output = run_dir / f"ppl-{mode}.json"
            command = [
                "/usr/bin/python3",
                str(PPL_WORKER),
                "--model-dir",
                str(MODEL_DIR),
                "--dataset-dir",
                str(DATASET_MOUNT),
                "--output",
                str(output),
                "--mm-device-do-normalize",
                mode,
            ]
            result = _run_logged(command, run_dir / f"ppl-{mode}.log")
            executions[mode] = result
            if result["returncode"] or not output.exists():
                raise RuntimeError(f"PPL worker {mode} failed")
            reports[mode] = json.loads(output.read_text())

        disabled, enabled = reports["false"], reports["true"]
        comparable = (
            disabled["status"] == enabled["status"] == "pass"
            and disabled["n_tokens"] == enabled["n_tokens"]
            and disabled["cases_sha256"] == enabled["cases_sha256"]
        )
        relative_difference = abs(enabled["ppl"] - disabled["ppl"]) / disabled["ppl"]
        token_parity = (
            enabled["details"]["generated_token_ids"]
            == disabled["details"]["generated_token_ids"]
        )
        passed = comparable and token_parity and relative_difference < PPL_TOLERANCE
        comparison = {
            "comparable": comparable,
            "exact_generated_token_parity": token_parity,
            "relative_ppl_difference": relative_difference,
            "tolerance": PPL_TOLERANCE,
            "status": "pass" if passed else "error",
        }
        _write_json(run_dir / "comparison.json", comparison)
        summary.update(
            {
                "status": comparison["status"],
                "comparison": comparison,
                "executions": executions,
            }
        )
        if not passed:
            raise AssertionError(f"PPL/output parity mismatch: {comparison}")
    except BaseException as error:
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
            }
        )
        _record_failure(run_dir, result, error)
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_json(RESULTS_MOUNT / "latest.json", {"run_id": summary["run_id"]})
        results_volume.commit()
    return summary


@app.function(
    image=image,
    volumes={
        MODEL_MOUNT: model_volume,
        DATASET_MOUNT: dataset_volume,
        RESULTS_MOUNT: results_volume,
    },
    timeout=60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    block_network=True,
)
def run_generation_parity(gpu_name: str) -> dict[str, Any]:
    """Run the committed HF/vLLM BF16 logprob parity test offline."""
    marker = _staging_marker()
    run_dir, summary = _new_run("generation-parity", marker, gpu_name)
    result: dict[str, Any] = {}
    try:
        _write_json(
            run_dir / "config.json",
            {
                **summary,
                "gpu": _gpu_compatibility(),
                "runtime": _runtime_inventory(),
                "test": GENERATION_TEST,
            },
        )
        command = ["/usr/bin/python3", "-m", "pytest", "-v", "-s", GENERATION_TEST]
        result = _run_logged(command, run_dir / "generation-parity.log")
        summary.update(
            {
                "result": result,
                "status": "pass" if result["returncode"] == 0 else "error",
            }
        )
        if result["returncode"]:
            raise AssertionError("generation parity pytest failed")
    except BaseException as error:
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
            }
        )
        _record_failure(run_dir, result, error)
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_json(RESULTS_MOUNT / "latest.json", {"run_id": summary["run_id"]})
        results_volume.commit()
    return summary


@app.local_entrypoint()
def stage() -> None:
    staged = stage_inputs.remote()
    verified = verify_staged_inputs.remote()
    print(
        json.dumps({"staged": staged, "verified": verified}, indent=2, sort_keys=True)
    )


@app.local_entrypoint()
def main(gpu: str = "L40S", suite: str = "ppl") -> None:
    if gpu != "L40S":
        raise ValueError("Parse 3.5 validation is budgeted for exactly one L40S")
    if suite == "ppl":
        result = run_ppl.with_options(gpu=gpu).remote(gpu)
    elif suite == "parity":
        result = run_generation_parity.with_options(gpu=gpu).remote(gpu)
    else:
        raise ValueError("suite must be 'ppl' or 'parity'")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise RuntimeError(f"validation status is {result['status']}")
