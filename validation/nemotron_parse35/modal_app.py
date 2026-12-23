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
HARNESS_DIR = Path("/opt/nemotron-parse35")
HARNESS_FILES = (
    "download_inputs.py",
    "hf_ppl_worker.py",
    "ppl_worker.py",
    "stage_inputs.py",
)
PPL_WORKER = HARNESS_DIR / "ppl_worker.py"
HF_PPL_WORKER = HARNESS_DIR / "hf_ppl_worker.py"
GENERATION_TEST = "tests/models/multimodal/generation/test_nemotron_parse_35.py"
MAX_LOG_BYTES = 20 * 1024 * 1024
WORKER_TIMEOUT_SECONDS = 45 * 60
REFERENCE_WORKER_TIMEOUT_SECONDS = 25 * 60
PPL_TOLERANCE = 0.01
EXPECTED_CUDA_VERSION = "13.2"
EXPECTED_GPU_CAPABILITY = [8, 9]
MIN_GPU_MEMORY_BYTES = 44 * 1024**3
MAX_STAGED_IMAGE_BYTES = 32 * 1024**2
MAX_STAGED_IMAGE_PIXELS = 100_000_000
MAX_STAGED_DATASET_BYTES = 512 * 1024**2
_PUBLIC_EXECUTION_FIELDS = (
    "phase",
    "returncode",
    "timed_out",
    "elapsed_seconds",
    "log",
    "log_bytes",
    "log_truncated",
)

try:
    REGISTRY_IMAGE = os.environ["VLLM_IMAGE"]
    RUNTIME_SOURCE_COMMIT = os.environ["VLLM_RUNTIME_SOURCE_COMMIT"]
    HARNESS_COMMIT = os.environ["VLLM_HARNESS_COMMIT"]
    HARNESS_SHA256 = os.environ["VLLM_HARNESS_SHA256"]
except KeyError as error:
    raise RuntimeError(
        "runtime image and harness provenance must be set by run-modal.sh"
    ) from error


def _is_lower_hex(value: str, length: int) -> bool:
    return len(value) == length and all(char in "0123456789abcdef" for char in value)


image_name, separator, image_digest = REGISTRY_IMAGE.rpartition("@sha256:")
if not image_name or not separator or not _is_lower_hex(image_digest, 64):
    raise ValueError("VLLM_IMAGE must be an immutable registry digest")
if not _is_lower_hex(RUNTIME_SOURCE_COMMIT, 40):
    raise ValueError("VLLM_RUNTIME_SOURCE_COMMIT must be a full Git commit")
if not _is_lower_hex(HARNESS_COMMIT, 40):
    raise ValueError("VLLM_HARNESS_COMMIT must be a full Git commit")
if not _is_lower_hex(HARNESS_SHA256, 64):
    raise ValueError("VLLM_HARNESS_SHA256 must be a SHA-256 digest")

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
        "VLLM_RUNTIME_SOURCE_COMMIT": RUNTIME_SOURCE_COMMIT,
        "VLLM_HARNESS_COMMIT": HARNESS_COMMIT,
        "VLLM_HARNESS_SHA256": HARNESS_SHA256,
        "VLLM_TEST_NEMOTRON_PARSE35_MODEL": str(MODEL_DIR),
    }
)
for local_name in HARNESS_FILES:
    image = image.add_local_file(
        Path(__file__).with_name(local_name),
        str(HARNESS_DIR / local_name),
        copy=True,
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


class ValidationComparisonError(RuntimeError):
    pass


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


def _tree_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _image_pixel_counts(paths: list[Path]) -> dict[str, int]:
    probe = subprocess.run(
        [
            "/usr/bin/python3",
            "-c",
            (
                "import json, sys\n"
                "from PIL import Image\n"
                "result = {}\n"
                "for path in json.load(sys.stdin):\n"
                "    with Image.open(path) as image:\n"
                "        result[path] = image.width * image.height\n"
                "json.dump(result, sys.stdout)\n"
            ),
        ],
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=True),
        input=json.dumps([str(path) for path in paths]),
        text=True,
        timeout=2 * 60,
    )
    if probe.returncode:
        detail = _redact(probe.stderr[-4000:])
        raise RuntimeError(f"staged image inspection failed:\n{detail}")
    return json.loads(probe.stdout)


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


def _run_logged(
    command: list[str],
    log_path: Path,
    *,
    phase: str,
    timeout_seconds: int = WORKER_TIMEOUT_SECONDS,
) -> dict[str, Any]:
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
        returncode = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(process.pid, signal.SIGKILL)
        returncode = process.wait()
    reader.join(timeout=30)
    return {
        "phase": phase,
        "returncode": returncode,
        "timed_out": timed_out,
        "elapsed_seconds": time.monotonic() - started,
        "log": log_path.name,
        "log_bytes": state["written"],
        "log_truncated": state["truncated"],
        "_diagnostic_tail": state["tail"],
    }


def _classify(result: dict[str, Any]) -> str:
    text = "\n".join(result.get("_diagnostic_tail", [])).lower()
    if "out of memory" in text or "cuda oom" in text:
        return "gpu_out_of_memory"
    if "no space left" in text:
        return "storage_exhausted"
    if result.get("timed_out"):
        return "timeout"
    if (
        "localentrynotfounderror" in text
        or "outgoing traffic has been disabled" in text
    ):
        return "offline_artifact_missing"
    if "image digest mismatch" in text or "pinned inputs are not staged" in text:
        return "staged_input_integrity"
    if "device-normalize=" in text and "resolved to" in text:
        return "normalization_flag_contract"
    if "prompt logprobs" in text:
        return "prompt_logprob_contract"
    if "error loading model" in text or "failed to load" in text:
        return "checkpoint_load_error"
    if "unrecognized configuration class" in text:
        return "checkpoint_loader_contract"
    if "outputs.loss" in text or "nonetype" in text and "loss" in text:
        return "checkpoint_loss_contract"
    if "mismatched token" in text or "logprobs not close" in text:
        return "output_parity_mismatch"
    return "test_execution_error"


def _public_execution(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in _PUBLIC_EXECUTION_FIELDS if key in result}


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
        "offline_artifact_missing": [
            "confirm the staged local model path is passed to every loader",
            "rerun the networkless staged-input verifier before allocating a GPU",
        ],
        "checkpoint_load_error": [
            "confirm the pinned model and executable-module hashes",
            "reproduce the load in the networkless CPU verifier",
        ],
        "checkpoint_loader_contract": [
            "compare the worker AutoModel class with config.json auto_map",
            "confirm trust_remote_code resolves the pinned model implementation",
        ],
        "checkpoint_loss_contract": [
            "inspect the pinned model forward output for logits and loss fields",
            "compute shifted-token cross-entropy directly when loss is absent",
        ],
    }
    return checks.get(
        classification,
        [
            "confirm image, source, model, and dataset digests",
            "inspect the private bounded log before spending another GPU allocation",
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
        or model.get("code_revision") != MODEL_REVISION
        or not model.get("remote_code_sha256")
    ):
        raise RuntimeError("staged model revision does not match the harness")
    checkpoint_config = json.loads((MODEL_DIR / "config.json").read_text())
    if checkpoint_config.get("auto_map", {}).get("AutoModel") != (
        "hf_nemotron_parse_modeling.NemotronParseForConditionalGeneration"
    ):
        raise RuntimeError("staged model AutoModel contract does not match the harness")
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
    images = []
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
        if _sha256(image) != case["image_sha256"]:
            raise RuntimeError(f"staged image failed integrity checks: {image.name}")
        images.append(image)
        total_bytes += size
    if total_bytes > MAX_STAGED_DATASET_BYTES:
        raise RuntimeError("staged dataset exceeds its aggregate byte limit")
    for image, pixels in _image_pixel_counts(images).items():
        if pixels > MAX_STAGED_IMAGE_PIXELS:
            raise RuntimeError(f"staged image exceeds pixel limit: {Path(image).name}")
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
        "code_revision": MODEL_REVISION,
        "snapshot_bytes": _tree_bytes(MODEL_DIR),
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
        "schema_version": 2,
        "run_id": run_id,
        "kind": kind,
        "status": "error",
        "image": REGISTRY_IMAGE,
        "runtime_source_commit": RUNTIME_SOURCE_COMMIT,
        "harness_commit": HARNESS_COMMIT,
        "harness_sha256": HARNESS_SHA256,
        "model": marker["model"],
        "dataset": marker["dataset"],
        "gpu_requested": gpu_name,
    }
    return run_dir, summary


def _write_evidence_manifest(run_dir: Path) -> None:
    artifacts = {}
    for path in sorted(run_dir.iterdir()):
        if (
            path.is_file()
            and path.name != "manifest.json"
            and not path.name.endswith(".tmp")
        ):
            artifacts[path.name] = {
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
    _write_json(
        run_dir / "manifest.json",
        {"schema_version": 1, "artifacts": artifacts},
    )


def _record_failure(run_dir: Path, result: dict[str, Any], error: BaseException) -> str:
    classification = _classify(result)
    if isinstance(error, ValidationComparisonError):
        classification = "output_parity_mismatch"
    elif "incompatible gpu runtime" in str(error).lower():
        classification = "incompatible_gpu_runtime"
    elif "staged" in str(error).lower() and (
        "integrity" in str(error).lower() or "revision" in str(error).lower()
    ):
        classification = "staged_input_integrity"
    exception_log = _redact(traceback.format_exc())[:MAX_LOG_BYTES]
    (run_dir / "exception.log").write_text(exception_log)
    _write_json(
        run_dir / "rca.json",
        {
            "schema_version": 2,
            "classification": classification,
            "error_type": type(error).__name__,
            "phase": result.get("phase", "orchestration"),
            "execution": _public_execution(result),
            "next_checks": _next_checks(classification),
        },
    )
    return classification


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
    result: dict[str, Any] = {"phase": "preflight"}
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
            result = _run_logged(
                command,
                run_dir / f"ppl-{mode}.log",
                phase=f"vllm_normalization_{'on' if mode == 'true' else 'off'}",
            )
            executions[mode] = _public_execution(result)
            if result["returncode"] or not output.exists():
                raise RuntimeError(f"PPL worker {mode} failed")
            reports[mode] = json.loads(output.read_text())

        result = {"phase": "comparison"}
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
            raise ValidationComparisonError("PPL/output parity mismatch")
    except BaseException as error:
        classification = _record_failure(run_dir, result, error)
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "classification": classification,
            }
        )
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_evidence_manifest(run_dir)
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
def run_reference_ppl(gpu_name: str) -> dict[str, Any]:
    """Compare Transformers, host-normalized, and device-normalized PPL."""
    marker = _staging_marker()
    run_dir, summary = _new_run("reference-ppl", marker, gpu_name)
    result: dict[str, Any] = {"phase": "preflight"}
    try:
        _write_json(
            run_dir / "config.json",
            {
                **summary,
                "gpu": _gpu_compatibility(),
                "runtime": _runtime_inventory(),
                "ppl_tolerance": PPL_TOLERANCE,
                "scoring": {
                    "dtype": "bfloat16",
                    "hf_prompt": "text-only; no added special tokens",
                    "vllm_prompt": "leading <pad> routing placeholder plus text",
                    "vllm_placeholder_excluded": True,
                    "first_text_token_excluded": True,
                    "samples": 60,
                },
            },
        )
        jobs = {
            "transformers": [
                "/usr/bin/python3",
                str(HF_PPL_WORKER),
                "--model-dir",
                str(MODEL_DIR),
                "--dataset-dir",
                str(DATASET_MOUNT),
                "--output",
                str(run_dir / "ppl-transformers.json"),
            ],
            "vllm_off": [
                "/usr/bin/python3",
                str(PPL_WORKER),
                "--model-dir",
                str(MODEL_DIR),
                "--dataset-dir",
                str(DATASET_MOUNT),
                "--output",
                str(run_dir / "ppl-vllm-off.json"),
                "--mm-device-do-normalize",
                "false",
                "--skip-first-text-token",
            ],
            "vllm_on": [
                "/usr/bin/python3",
                str(PPL_WORKER),
                "--model-dir",
                str(MODEL_DIR),
                "--dataset-dir",
                str(DATASET_MOUNT),
                "--output",
                str(run_dir / "ppl-vllm-on.json"),
                "--mm-device-do-normalize",
                "true",
                "--skip-first-text-token",
            ],
        }
        phases = {
            "transformers": "hf_reference",
            "vllm_off": "vllm_normalization_off",
            "vllm_on": "vllm_normalization_on",
        }
        outputs = {
            "transformers": run_dir / "ppl-transformers.json",
            "vllm_off": run_dir / "ppl-vllm-off.json",
            "vllm_on": run_dir / "ppl-vllm-on.json",
        }
        reports = {}
        executions = {}
        for name, command in jobs.items():
            result = _run_logged(
                command,
                run_dir / f"{name}.log",
                phase=phases[name],
                timeout_seconds=REFERENCE_WORKER_TIMEOUT_SECONDS,
            )
            executions[name] = _public_execution(result)
            if result["returncode"] or not outputs[name].exists():
                raise RuntimeError(f"{phases[name]} worker failed")
            reports[name] = json.loads(outputs[name].read_text())

        result = {"phase": "comparison"}
        hf = reports["transformers"]
        disabled = reports["vllm_off"]
        enabled = reports["vllm_on"]
        comparable = (
            hf["status"] == disabled["status"] == enabled["status"] == "pass"
            and len({hf["n_tokens"], disabled["n_tokens"], enabled["n_tokens"]}) == 1
            and len(
                {
                    hf["cases_sha256"],
                    disabled["cases_sha256"],
                    enabled["cases_sha256"],
                }
            )
            == 1
        )
        differences = {
            "hf_vs_vllm_off": abs(disabled["ppl"] - hf["ppl"]) / hf["ppl"],
            "hf_vs_vllm_on": abs(enabled["ppl"] - hf["ppl"]) / hf["ppl"],
            "vllm_off_vs_on": abs(enabled["ppl"] - disabled["ppl"]) / disabled["ppl"],
        }
        token_parity = (
            enabled["details"]["generated_token_ids"]
            == disabled["details"]["generated_token_ids"]
        )
        passed = (
            comparable
            and token_parity
            and all(value < PPL_TOLERANCE for value in differences.values())
        )
        comparison = {
            "status": "pass" if passed else "error",
            "comparable": comparable,
            "exact_vllm_generated_token_parity": token_parity,
            "relative_ppl_differences": differences,
            "tolerance": PPL_TOLERANCE,
            "ppl": {name: report["ppl"] for name, report in reports.items()},
            "scored_tokens": hf["n_tokens"],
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
            raise ValidationComparisonError("HF/vLLM PPL comparison failed")
    except BaseException as error:
        classification = _record_failure(run_dir, result, error)
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "classification": classification,
            }
        )
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_evidence_manifest(run_dir)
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
    result: dict[str, Any] = {"phase": "preflight"}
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
        result = _run_logged(
            command,
            run_dir / "generation-parity.log",
            phase="generation_parity",
        )
        summary.update(
            {
                "result": _public_execution(result),
                "status": "pass" if result["returncode"] == 0 else "error",
            }
        )
        if result["returncode"]:
            raise RuntimeError("generation parity pytest failed")
    except BaseException as error:
        classification = _record_failure(run_dir, result, error)
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "classification": classification,
            }
        )
    finally:
        _write_json(run_dir / "summary.json", summary)
        _write_evidence_manifest(run_dir)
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
    elif suite == "reference-ppl":
        result = run_reference_ppl.with_options(gpu=gpu).remote(gpu)
    elif suite == "parity":
        result = run_generation_parity.with_options(gpu=gpu).remote(gpu)
    else:
        raise ValueError("suite must be 'ppl', 'reference-ppl', or 'parity'")
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise RuntimeError(f"validation status is {result['status']}")
