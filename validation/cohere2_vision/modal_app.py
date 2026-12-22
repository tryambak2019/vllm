# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stage pinned inputs and run the exact Cohere2 Vision PPL test on Modal."""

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
from textwrap import dedent
from typing import Any

import modal

APP_NAME = "vllm-cohere2-vision-validation"
MODEL_ID = "hf-tiny-v2/tiny-random-Cohere2VisionForConditionalGeneration"
MODEL_REVISION = "ca5be3c9df07de3d3df3b5b016e11ee5f03e3591"
DATASET_ID = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
PRODUCT_COMMIT = "0a657ccd11f7b0f22869fcc04bbed35934b579e5"
TEST_PATH = "tests/models/multimodal/generation_ppl_test/test_cohere2_vision.py"
TEST_PYTHON = "/usr/bin/python3"
CACHE_MOUNT = Path("/root/.cache/huggingface")
RESULTS_MOUNT = Path("/results")
MAX_LOG_BYTES = 20 * 1024 * 1024
PYTEST_TIMEOUT_SECONDS = 50 * 60
EXPECTED_CUDA_VERSION = "13.2"
EXPECTED_GPU_CAPABILITY = [8, 9]
MIN_GPU_MEMORY_BYTES = 22 * 1024**3

try:
    REGISTRY_IMAGE = os.environ["VLLM_IMAGE"]
except KeyError as error:
    raise RuntimeError(
        "VLLM_IMAGE must be an immutable @sha256 registry reference"
    ) from error
if "@sha256:" not in REGISTRY_IMAGE:
    raise ValueError("VLLM_IMAGE must be an immutable @sha256 registry reference")

image = modal.Image.from_registry(
    REGISTRY_IMAGE,
    setup_dockerfile_commands=["ENTRYPOINT []", "CMD []"],
    add_python="3.14",
    platform="linux/amd64",
).env({"VLLM_IMAGE": REGISTRY_IMAGE})
cache_volume = modal.Volume.from_name(
    "vllm-cohere2-vision-hf-cache", create_if_missing=True, version=2
)
results_volume = modal.Volume.from_name(
    "vllm-cohere2-vision-results", create_if_missing=True, version=2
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
    env["HF_HOME"] = str(CACHE_MOUNT)
    if offline:
        env.update(
            {
                "HF_DATASETS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    else:
        for key in (
            "HF_DATASETS_OFFLINE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        ):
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
    env = _subprocess_env(offline=True)
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        }
    )
    process = subprocess.Popen(
        command,
        cwd="/vllm-workspace",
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
        returncode = process.wait(timeout=PYTEST_TIMEOUT_SECONDS)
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
    if "assert abs(differ) < tol" in text:
        return "ppl_mismatch"
    if "maximum context length" in text and "exceeds this limit" in text:
        return "prompt_too_long"
    if "image features and image tokens do not match" in text:
        return "image_token_contract_mismatch"
    if "couldn't reach" in text or "not found in the cached" in text:
        return "staged_input_missing"
    return "test_execution_error"


def _next_checks(classification: str) -> list[str]:
    if classification == "prompt_too_long":
        return [
            "measure processed prompt lengths against the model context limit",
            "use a compatible checkpoint or an explicit synthetic config override",
            "do not truncate through an expanded multimodal span",
        ]
    if classification == "image_token_contract_mismatch":
        return [
            "compare the model config and processor image token IDs",
            "compare both image token counts in the first processed prompt",
            "run the CPU reference-input contract before another GPU run",
        ]
    return [
        "confirm staged model and dataset revisions",
        "compare flag-on and flag-off token counts and PPL",
        "compare processor normalization immediately before the vision encoder",
    ]


def _ppl_report(log_path: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    current: dict[str, Any] = {}
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith("mm_device_do_normalize:"):
            if current:
                reports.append(current)
            current = {"mm_device_do_normalize": line.rsplit(" ", 1)[-1] == "True"}
        elif current and line.startswith("VLLM:"):
            current["vllm"] = float(line.rsplit(" ", 1)[-1])
        elif current and line.startswith("Transformers:"):
            current["transformers"] = float(line.rsplit(" ", 1)[-1])
        elif current and line.startswith("Difference (%):"):
            current["relative_difference_percent"] = float(line.rsplit(" ", 1)[-1])
            reports.append(current)
            current = {}
    if current:
        reports.append(current)
    return reports


def _input_contract_reports(log_path: Path) -> list[dict[str, Any]]:
    reports: list[dict[str, Any]] = []
    mm_device_do_normalize: bool | None = None
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith("mm_device_do_normalize:"):
            mm_device_do_normalize = line.rsplit(" ", 1)[-1] == "True"
        elif line.startswith("HF input contract:"):
            report = json.loads(line.removeprefix("HF input contract:").strip())
            report["mm_device_do_normalize"] = mm_device_do_normalize
            reports.append(report)
    return reports


def _runtime_inventory() -> dict[str, Any]:
    output = subprocess.check_output(
        [
            TEST_PYTHON,
            "-c",
            (
                "import importlib.metadata, json, torch; "
                "print(json.dumps({'cuda': torch.version.cuda, 'packages': {"
                "name: importlib.metadata.version(name) for name in "
                "('datasets', 'pytest', 'torch', 'transformers', 'vllm')}}))"
            ),
        ],
        env=_subprocess_env(offline=True),
        text=True,
        timeout=30,
    )
    return json.loads(output)


def _reference_input_contract() -> dict[str, Any]:
    script = dedent(
        f"""
        import json
        import torch
        from datasets import load_dataset
        from transformers import (
            AutoConfig,
            AutoModelForImageTextToText,
            AutoProcessor,
            AutoTokenizer,
        )

        model_id = {MODEL_ID!r}
        revision = {MODEL_REVISION!r}
        processor = AutoProcessor.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
        config = AutoConfig.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
        assert tokenizer.name_or_path and processor.tokenizer
        processor.patch_size = config.vision_config.image_size // (
            config.vision_config.patch_size * config.downsample_factor
        )
        dataset = load_dataset({DATASET_ID!r}, split="train")
        assert len(dataset) == 60
        row = dataset[0]
        image = row["image"].convert("RGB")
        conversation = [
            {{
                "role": "user",
                "content": [
                    {{"type": "image"}},
                    {{"type": "text", "text": row["question"]}},
                ],
            }},
            {{
                "role": "assistant",
                "content": [{{"type": "text", "text": row["gpt_answer"]}}],
            }},
        ]
        prompt = processor.apply_chat_template(
            conversation, add_generation_prompt=False, tokenize=False
        )
        inputs = processor(
            text=[prompt], images=[image], padding=True, return_tensors="pt"
        )
        input_ids = inputs["input_ids"]
        raw_config_id = config.image_token_id
        processor_id = processor.image_token_id
        report = {{
            "raw_config_image_token_count": int((input_ids == raw_config_id).sum()),
            "raw_config_image_token_id": raw_config_id,
            "processor_image_token_count": int((input_ids == processor_id).sum()),
            "processor_image_token_id": processor_id,
            "input_shapes": {{
                key: list(value.shape)
                for key, value in inputs.items()
                if hasattr(value, "shape")
            }},
            "input_dtypes": {{
                key: str(value.dtype)
                for key, value in inputs.items()
                if hasattr(value, "dtype")
            }},
        }}
        config.image_token_id = processor_id
        config.text_config.max_position_embeddings = 1280
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, config=config, local_files_only=True
        )
        with torch.inference_mode():
            logits = model(**inputs).logits
        report.update(
            {{
                "effective_config_image_token_count": int(
                    (input_ids == config.image_token_id).sum()
                ),
                "effective_config_image_token_id": config.image_token_id,
                "reference_forward_logits_shape": list(logits.shape),
            }}
        )
        print(json.dumps(report, sort_keys=True))
        """
    )
    output = subprocess.check_output(
        [TEST_PYTHON, "-c", script],
        env=_subprocess_env(offline=True),
        text=True,
        timeout=10 * 60,
    )
    return json.loads(output.splitlines()[-1])


def _gpu_compatibility() -> dict[str, Any]:
    output = subprocess.check_output(
        [
            TEST_PYTHON,
            "-c",
            (
                "import json, torch; "
                "assert torch.cuda.is_available(); "
                "p=torch.cuda.get_device_properties(0); "
                "capability=list(torch.cuda.get_device_capability(0)); "
                "print(json.dumps({'capability': capability, "
                "'cuda': torch.version.cuda, 'memory_bytes': p.total_memory, "
                "'name': p.name}))"
            ),
        ],
        env=_subprocess_env(offline=True),
        text=True,
        timeout=30,
    )
    compatibility = json.loads(output)
    if (
        "L4" not in compatibility["name"]
        or compatibility["capability"] != EXPECTED_GPU_CAPABILITY
        or compatibility["cuda"] != EXPECTED_CUDA_VERSION
        or compatibility["memory_bytes"] < MIN_GPU_MEMORY_BYTES
    ):
        raise RuntimeError(f"incompatible GPU runtime: {compatibility}")
    return compatibility


@app.function(
    image=image,
    volumes={CACHE_MOUNT: cache_volume},
    timeout=2 * 60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
)
def stage_inputs() -> dict[str, Any]:
    """Populate a private cache from immutable public revisions without a GPU."""
    command = [
        TEST_PYTHON,
        "-c",
        (
            "from datasets import load_dataset; "
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download({MODEL_ID!r}, revision={MODEL_REVISION!r}); "
            f"d=load_dataset({DATASET_ID!r}, revision={DATASET_REVISION!r}, "
            "split='train'); assert len(d) == 60; print(len(d))"
        ),
    ]
    output = subprocess.run(
        command,
        check=False,
        capture_output=True,
        env=_subprocess_env(offline=False),
        text=True,
        timeout=100 * 60,
    )
    if output.returncode:
        detail = _redact((output.stdout + output.stderr)[-4000:])
        raise RuntimeError(f"input staging failed ({output.returncode}):\n{detail}")
    # Prove the exact test's unpinned dataset call and all model artifacts
    # resolve offline, then run one corrected reference-model input.
    reference_input_contract = _reference_input_contract()
    collection = subprocess.run(
        [TEST_PYTHON, "-m", "pytest", "--collect-only", "-q", TEST_PATH],
        check=False,
        capture_output=True,
        cwd="/vllm-workspace",
        env=_subprocess_env(offline=True),
        text=True,
        timeout=10 * 60,
    )
    if collection.returncode or "2 tests collected" not in collection.stdout:
        detail = _redact((collection.stdout + collection.stderr)[-4000:])
        raise RuntimeError(
            f"offline pytest collection failed ({collection.returncode}):\n{detail}"
        )
    marker = {
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {
            "repo_id": DATASET_ID,
            "revision": DATASET_REVISION,
            "samples": 60,
        },
        "artifact_closure": ["config", "model", "processor", "tokenizer"],
        "reference_input_contract": reference_input_contract,
    }
    _write_json(CACHE_MOUNT / ".cohere2-vision-inputs.json", marker)
    cache_volume.commit()
    return {
        **marker,
        "pytest_collection": "2 tests collected",
        "runtime": _runtime_inventory(),
        "stage_output": _redact(output.stdout.strip()),
    }


@app.function(
    image=image,
    volumes={CACHE_MOUNT: cache_volume, RESULTS_MOUNT: results_volume},
    timeout=60 * 60,
    max_containers=1,
    min_containers=0,
    buffer_containers=0,
    scaledown_window=2,
    block_network=True,
)
def run_exact_pytest(gpu_name: str) -> dict[str, Any]:
    """Run both committed normalization parameters and persist bounded evidence."""
    marker_path = CACHE_MOUNT / ".cohere2-vision-inputs.json"
    if not marker_path.exists():
        raise RuntimeError("pinned inputs are not staged")
    marker = json.loads(marker_path.read_text())
    if (
        marker["model"]["revision"] != MODEL_REVISION
        or marker["dataset"]["revision"] != DATASET_REVISION
    ):
        raise RuntimeError("staged input revisions do not match the harness")

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    run_dir = RESULTS_MOUNT / run_id
    run_dir.mkdir(parents=True)
    log_path = run_dir / "pytest.log"
    command = [TEST_PYTHON, "-m", "pytest", "-v", "-s", TEST_PATH]
    summary: dict[str, Any] = {
        "schema_version": 1,
        "run_id": run_id,
        "status": "error",
        "image": REGISTRY_IMAGE,
        "product_commit": PRODUCT_COMMIT,
        "model": marker["model"],
        "dataset": marker["dataset"],
        "reference_input_contract": marker.get("reference_input_contract"),
        "gpu_requested": gpu_name,
        "test": TEST_PATH,
    }
    result: dict[str, Any] = {}
    try:
        gpu_inventory = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=30,
        ).strip()
        runtime = _runtime_inventory()
        gpu_compatibility = _gpu_compatibility()
        _write_json(
            run_dir / "config.json",
            {
                **summary,
                "command": command,
                "gpu_compatibility": gpu_compatibility,
                "gpu_inventory": gpu_inventory,
                "runtime": runtime,
            },
        )
        result = _run_logged(command, log_path)
        reports = _ppl_report(log_path)
        input_contract_reports = _input_contract_reports(log_path)
        status = "pass" if result["returncode"] == 0 else "error"
        summary.update(
            {
                "status": status,
                "result": result,
                "ppl_reports": reports,
                "input_contract_reports": input_contract_reports,
            }
        )
        if result["returncode"] != 0:
            classification = _classify(result)
            _write_json(
                run_dir / "rca.json",
                {
                    "classification": classification,
                    "authoritative_returncode": result["returncode"],
                    "input_contract_reports": input_contract_reports,
                    "log_tail": result["log_tail"],
                    "next_checks": _next_checks(classification),
                },
            )
    except BaseException as error:
        summary.update(
            {
                "status": "error",
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
            }
        )
        _write_json(
            run_dir / "rca.json",
            {
                "classification": _classify(result),
                "error_type": type(error).__name__,
                "error": _redact(str(error)),
                "traceback": _redact(traceback.format_exc()),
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
def main(gpu: str = "L4") -> None:
    if gpu != "L4":
        raise ValueError("Cohere2 Vision validation is budgeted for exactly one L4")
    result = run_exact_pytest.with_options(gpu=gpu).remote(gpu)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["status"] != "pass":
        raise RuntimeError(f"validation status is {result['status']}")
