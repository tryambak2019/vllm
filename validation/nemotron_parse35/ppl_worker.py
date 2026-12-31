# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure Parse 3.5 prompt PPL for one vLLM normalization mode."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

IMAGE_TOKEN_ID = 1
CAPTURED_CONTENT_HW = [17, 65]
CAPTURED_CANVAS_HW = (32, 128)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _load_cases(dataset_dir: Path) -> tuple[list[dict[str, Any]], str]:
    manifest = dataset_dir / "cases.json"
    cases = json.loads(manifest.read_text())
    if not isinstance(cases, list) or len(cases) != 60:
        raise ValueError(f"expected 60 cases, found {len(cases)}")
    for case in cases:
        image = dataset_dir / case["image"]
        if _sha256(image) != case["image_sha256"]:
            raise ValueError(f"image digest mismatch: {image.name}")
    return cases, _sha256(manifest)


def _inventory() -> dict[str, Any]:
    properties = torch.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "vllm")
        },
        "cuda": {
            "torch_version": torch.version.cuda,
            "device_name": properties.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": properties.total_memory,
        },
    }


def _captured_case(case: dict[str, Any], dataset_dir: Path) -> tuple[dict, str]:
    image = Image.open(dataset_dir / case["image"]).convert("RGB")
    content = image.resize(CAPTURED_CONTENT_HW[::-1], Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", CAPTURED_CANVAS_HW[::-1], (255, 255, 255))
    canvas.paste(content, (0, 0))
    canvas_sha256 = hashlib.sha256(canvas.tobytes()).hexdigest()
    captured = {
        "prompt": case["prompt"],
        "image": canvas,
        "content_hw": CAPTURED_CONTENT_HW,
    }
    return captured, canvas_sha256


def _ppl(
    model_dir: Path,
    dataset_dir: Path,
    cases: list[dict[str, Any]],
    device_normalize: bool,
    skip_first_text_token: bool,
) -> tuple[float, int, dict[str, Any]]:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TextPrompt

    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.7,
        max_model_len=16384,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 1},
        mm_device_do_normalize=device_normalize,
        trust_remote_code=True,
    )
    model_config = llm.llm_engine.model_config
    actual_flag = model_config.get_multimodal_config().mm_device_do_normalize
    if actual_flag is not device_normalize:
        raise AssertionError(
            f"device-normalize={device_normalize} resolved to {actual_flag!r}"
        )
    if "RadioMBartPrefixForCausalLM" not in model_config.architectures:
        raise AssertionError(f"unexpected architecture: {model_config.architectures}")

    inputs: list[TextPrompt] = []
    for case in cases:
        image = case["image"]
        inputs.append(
            {
                "prompt": "<pad>" + case["prompt"],
                "multi_modal_data": {
                    "image": image
                    if isinstance(image, Image.Image)
                    else Image.open(dataset_dir / image).convert("RGB")
                },
                **(
                    {"mm_processor_kwargs": {"content_hw": case["content_hw"]}}
                    if "content_hw" in case
                    else {}
                ),
            }
        )
    started = time.monotonic()
    outputs = llm.generate(
        inputs,
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0),
        use_tqdm=False,
    )
    inference_seconds = time.monotonic() - started

    nll_sum = torch.tensor(0.0, dtype=torch.float64)
    n_tokens = 0
    generated_token_ids = []
    for output in outputs:
        token_data = output.prompt_logprobs
        if token_data is None or token_data[0] is not None:
            raise AssertionError("invalid vLLM prompt logprobs")
        logprobs = []
        for item in token_data[1:]:
            if item is None or len(item) != 1:
                raise AssertionError("expected one prompt logprob per token")
            token_id, logprob = next(iter(item.items()))
            if token_id != IMAGE_TOKEN_ID:
                logprobs.append(logprob.logprob)
        if skip_first_text_token:
            logprobs = logprobs[1:]
        nll_sum -= torch.tensor(logprobs, dtype=torch.float64).sum()
        n_tokens += len(logprobs)
        generated_token_ids.append(output.outputs[0].token_ids)

    mean_nll = float(nll_sum / n_tokens)
    details = {
        "architecture": model_config.architectures,
        "dtype": str(model_config.dtype),
        "head_dtype": str(model_config.head_dtype),
        "inference_seconds": inference_seconds,
        "mm_device_do_normalize_requested": device_normalize,
        "mm_device_do_normalize_actual": actual_flag,
        "first_text_token_scored": not skip_first_text_token,
        "generated_token_ids": generated_token_ids,
        "mean_nll": mean_nll,
    }
    return math.exp(mean_nll), n_tokens, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--mm-device-do-normalize", choices=("true", "false"), required=True
    )
    parser.add_argument("--skip-first-text-token", action="store_true")
    parser.add_argument("--captured-content-hw", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    cases, manifest_sha256 = _load_cases(args.dataset_dir)
    canvas_sha256 = None
    if args.captured_content_hw:
        captured, canvas_sha256 = _captured_case(cases[0], args.dataset_dir)
        cases = [captured]
        manifest_sha256 = hashlib.sha256(
            (manifest_sha256 + canvas_sha256).encode()
        ).hexdigest()
    started = time.monotonic()
    enabled = args.mm_device_do_normalize == "true"
    ppl, tokens, details = _ppl(
        args.model_dir,
        args.dataset_dir,
        cases,
        enabled,
        args.skip_first_text_token,
    )
    if canvas_sha256 is not None:
        details["captured_content_hw"] = CAPTURED_CONTENT_HW
        details["captured_canvas_sha256"] = canvas_sha256
    result = {
        "schema_version": 1,
        "status": "pass" if math.isfinite(ppl) else "error",
        "engine": "vllm",
        "ppl": ppl,
        "n_tokens": tokens,
        "n_samples": len(cases),
        "cases_sha256": manifest_sha256,
        "elapsed_seconds": time.monotonic() - started,
        "inventory": _inventory(),
        "details": details,
    }
    _write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
