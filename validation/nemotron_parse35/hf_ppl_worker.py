# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measure the pinned Transformers Parse 3.5 prompt PPL reference."""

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
from transformers import AutoModel, AutoProcessor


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
            name: importlib.metadata.version(name) for name in ("torch", "transformers")
        },
        "cuda": {
            "torch_version": torch.version.cuda,
            "device_name": properties.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": properties.total_memory,
        },
    }


@torch.inference_mode()
def _ppl(
    model_dir: Path,
    dataset_dir: Path,
    cases: list[dict[str, Any]],
) -> tuple[float, int, dict[str, Any]]:
    processor = AutoProcessor.from_pretrained(
        model_dir, trust_remote_code=True, local_files_only=True
    )
    model = AutoModel.from_pretrained(
        model_dir,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
    ).to("cuda")
    model.eval()

    nll_sum = torch.tensor(0.0, dtype=torch.float32)
    n_tokens = 0
    started = time.monotonic()
    for case in cases:
        with Image.open(dataset_dir / case["image"]) as source:
            image = source.convert("RGB")
        inputs = processor(
            text=[case["prompt"]],
            images=[image],
            add_special_tokens=False,
            padding=True,
            return_tensors="pt",
        )
        inputs.pop("labels", None)
        inputs = inputs.to("cuda")
        input_ids = inputs["input_ids"]
        labels = input_ids.masked_fill(inputs["attention_mask"] == 0, -100)
        outputs = model(**inputs, use_cache=False)
        if outputs.logits.shape[:2] != labels.shape:
            raise AssertionError(
                f"logit/label shape mismatch: {outputs.logits.shape[:2]} != "
                f"{labels.shape}"
            )
        shift_labels = labels[:, 1:]
        loss_sum = torch.nn.functional.cross_entropy(
            outputs.logits[:, :-1].to(torch.float32).flatten(0, 1),
            shift_labels.flatten(),
            ignore_index=-100,
            reduction="sum",
        )
        num_loss_tokens = int((shift_labels != -100).sum())
        nll_sum += loss_sum.cpu()
        n_tokens += num_loss_tokens

    mean_nll = float(nll_sum / n_tokens)
    return (
        math.exp(mean_nll),
        n_tokens,
        {
            "architecture": type(model).__name__,
            "dtype": str(next(model.parameters()).dtype),
            "inference_seconds": time.monotonic() - started,
            "mean_nll": mean_nll,
            "prompt_contract": "text-only; no added special tokens",
            "first_text_token_scored": False,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    cases, manifest_sha256 = _load_cases(args.dataset_dir)
    started = time.monotonic()
    ppl, tokens, details = _ppl(args.model_dir, args.dataset_dir, cases)
    result = {
        "schema_version": 1,
        "status": "pass" if math.isfinite(ppl) else "error",
        "engine": "transformers",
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
