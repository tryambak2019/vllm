# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Materialize pinned OpenVLA Step 1 inputs on mounted Modal Volumes."""

import hashlib
import json
from pathlib import Path
from typing import Any

from datasets import Image as DatasetImage
from datasets import load_dataset

MODEL_ID = "openvla/openvla-7b"
MODEL_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
DATASET_ID = "lmms-lab-encoder/llava-bench-in-the-wild"
DATASET_REVISION = "2c88d835d509b1372066db42ab7799255dbe9da2"
MODEL_DIR = Path("/models/openvla-7b")
DATASET_DIR = Path("/dataset")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _prompt(question: str) -> str:
    instruction = question.strip().rstrip(".?!").lower()
    return f"<s>In: What action should the robot take to {instruction}?\nOut: "


def main() -> None:
    snapshot = DATASET_DIR / "snapshot"
    parquet_files = sorted(str(path) for path in snapshot.rglob("*.parquet"))
    if not parquet_files:
        raise RuntimeError("pinned dataset snapshot contains no parquet files")
    dataset = load_dataset("parquet", data_files=parquet_files, split="train")
    dataset = dataset.cast_column("image", DatasetImage(decode=False))
    if len(dataset) != 60:
        raise RuntimeError(f"expected 60 dataset rows, found {len(dataset)}")

    image_dir = DATASET_DIR / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for index, row in enumerate(dataset):
        image_path = image_dir / f"{index:03d}.image"
        encoded = row["image"]
        image_bytes = encoded["bytes"]
        if image_bytes is None:
            image_bytes = Path(encoded["path"]).read_bytes()
        image_path.write_bytes(image_bytes)
        cases.append(
            {
                "index": index,
                "question": row["question"],
                "reference_answer": row["gpt_answer"],
                "prompt": _prompt(row["question"]),
                "image": str(image_path.relative_to(DATASET_DIR)),
                "image_sha256": _sha256(image_path),
            }
        )
    _write_json(DATASET_DIR / "cases.json", cases)
    result = {
        "model": {"repo_id": MODEL_ID, "revision": MODEL_REVISION},
        "dataset": {
            "repo_id": DATASET_ID,
            "revision": DATASET_REVISION,
            "samples": len(cases),
            "cases_sha256": _sha256(DATASET_DIR / "cases.json"),
        },
    }
    _write_json(MODEL_DIR / ".openvla-step1-model.json", result["model"])
    _write_json(
        DATASET_DIR / ".openvla-step1-dataset.json",
        {key: result["dataset"][key] for key in ("repo_id", "revision", "samples")},
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
