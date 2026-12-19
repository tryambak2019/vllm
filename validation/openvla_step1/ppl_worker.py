# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run one side of the pinned OpenVLA Step 1 PPL comparison."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

IMAGE_TOKEN_ID = 32000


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


def _inventory(engine: str) -> dict[str, Any]:
    packages = ["torch", "transformers", "timm", "tokenizers"]
    if engine == "vllm":
        packages.append("vllm")
    return {
        "engine": engine,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in packages},
        "cuda": {
            "available": torch.cuda.is_available(),
            "torch_version": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        },
    }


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


def _vllm_ppl(
    model_dir: Path, dataset_dir: Path, cases: list[dict[str, Any]]
) -> tuple[float, int, dict[str, Any]]:
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=str(model_dir),
        dtype="bfloat16",
        enforce_eager=True,
        gpu_memory_utilization=0.7,
        max_model_len=2048,
        max_num_seqs=1,
        mm_device_do_normalize=False,
        trust_remote_code=False,
    )
    model_config = llm.llm_engine.model_config
    actual_flag = model_config.multimodal_config.mm_device_do_normalize
    if actual_flag is not False:
        raise AssertionError(f"flag-off baseline resolved to {actual_flag!r}")
    if "OpenVLAForActionPrediction" not in model_config.architectures:
        raise AssertionError(f"unexpected architecture: {model_config.architectures}")

    inputs = [
        {
            "prompt": case["prompt"],
            "multi_modal_data": {
                "image": Image.open(dataset_dir / case["image"]).convert("RGB")
            },
        }
        for case in cases
    ]
    outputs = llm.generate(
        inputs,
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0),
        use_tqdm=False,
    )

    nll_sum = torch.tensor(0.0, dtype=torch.float32)
    n_tokens = 0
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
        nll_sum -= torch.tensor(logprobs, dtype=torch.float32).sum()
        n_tokens += len(logprobs)

    details = {
        "architecture": model_config.architectures,
        "dtype": str(model_config.dtype),
        "head_dtype": str(model_config.head_dtype),
        "mm_device_do_normalize_requested": False,
        "mm_device_do_normalize_actual": actual_flag,
    }
    return float(torch.exp(nll_sum / n_tokens)), n_tokens, details


@torch.inference_mode()
def _hf_ppl(
    model_dir: Path, dataset_dir: Path, cases: list[dict[str, Any]]
) -> tuple[float, int, dict[str, Any]]:
    from transformers import AutoModelForVision2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=True
    )
    model = AutoModelForVision2Seq.from_pretrained(
        model_dir,
        attn_implementation="eager",
        low_cpu_mem_usage=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to("cuda")
    model.eval()

    nll_sum = torch.tensor(0.0, dtype=torch.float32)
    n_tokens = 0
    for case in cases:
        image = Image.open(dataset_dir / case["image"]).convert("RGB")
        inputs = processor(
            text=[case["prompt"]],
            images=[image],
            padding=True,
            return_tensors="pt",
        )
        inputs.pop("labels", None)
        inputs = inputs.to("cuda", dtype=torch.bfloat16)
        input_ids = inputs["input_ids"]
        labels = input_ids.masked_fill(input_ids == IMAGE_TOKEN_ID, -100)
        outputs = model(**inputs, labels=labels)
        num_loss_tokens = int((labels[:, 1:] != -100).sum())
        nll_sum += outputs.loss.to(torch.float32).cpu() * num_loss_tokens
        n_tokens += num_loss_tokens

    remote_code = {}
    for name in (
        "configuration_prismatic.py",
        "modeling_prismatic.py",
        "processing_prismatic.py",
    ):
        path = model_dir / name
        if path.exists():
            remote_code[name] = _sha256(path)
    return (
        float(torch.exp(nll_sum / n_tokens)),
        n_tokens,
        {"dtype": str(next(model.parameters()).dtype), "remote_code": remote_code},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=("vllm", "hf"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    cases, manifest_sha256 = _load_cases(args.dataset_dir)
    started = time.time()
    runner = _vllm_ppl if args.engine == "vllm" else _hf_ppl
    ppl, tokens, details = runner(args.model_dir, args.dataset_dir, cases)
    result = {
        "schema_version": 1,
        "status": "pass" if math.isfinite(ppl) else "error",
        "engine": args.engine,
        "ppl": ppl,
        "n_tokens": tokens,
        "n_samples": len(cases),
        "cases_sha256": manifest_sha256,
        "elapsed_seconds": time.time() - started,
        "inventory": _inventory(args.engine),
        "details": details,
    }
    _write_json(args.output, result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    main()
