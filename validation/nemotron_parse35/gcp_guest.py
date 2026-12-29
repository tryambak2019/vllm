# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the pinned Parse 3.5 PPL workers inside an offline GCP container."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HARNESS = Path("/opt/nemotron-parse35")
MODEL = Path("/models/nemotron-3.5-parse")
DATASET = Path("/dataset")
RESULTS = Path("/results")
MAX_LOG_BYTES = 20 * 1024 * 1024
MIN_GPU_MEMORY = 44 * 1024**3
REVISIONS = {
    "model": "c06ae3d0360b0c7ad02dd2c8ca678eb8d379f423",
    "dataset": "2c88d835d509b1372066db42ab7799255dbe9da2",
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def offline_env() -> dict[str, str]:
    blocked = ("TOKEN", "SECRET", "PASSWORD", "AUTH", "API_KEY", "ACCESS_KEY")
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(word in key.upper() for word in blocked)
    }
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    return env


def stage() -> None:
    subprocess.run([sys.executable, str(HARNESS / "download_inputs.py")], check=True)
    subprocess.run([sys.executable, str(HARNESS / "stage_inputs.py")], check=True)
    verify_inputs()


def verify_inputs() -> str:
    model = json.loads((MODEL / ".parse35-model.json").read_text())
    dataset = json.loads((DATASET / ".parse35-dataset.json").read_text())
    if model["revision"] != REVISIONS["model"]:
        raise ValueError("model revision mismatch")
    if dataset["revision"] != REVISIONS["dataset"] or dataset["samples"] != 60:
        raise ValueError("dataset revision or count mismatch")
    cases_file = DATASET / "cases.json"
    if digest(cases_file) != dataset["cases_sha256"]:
        raise ValueError("case manifest digest mismatch")
    cases = json.loads(cases_file.read_text())
    if len(cases) != 60:
        raise ValueError("case count mismatch")
    for case in cases:
        image = (DATASET / case["image"]).resolve()
        if (
            not image.is_relative_to(DATASET.resolve())
            or digest(image) != case["image_sha256"]
        ):
            raise ValueError("image digest mismatch")
    return digest(cases_file)


def gpu_inventory(expected: str, expected_arch: str) -> dict:
    import torch

    if not torch.cuda.is_available() or torch.accelerator.device_count() != 1:
        raise RuntimeError("exactly one CUDA device is required")
    gpu = torch.cuda.get_device_properties(0)
    if expected.lower() not in gpu.name.lower():
        raise RuntimeError(f"GPU type mismatch: {gpu.name}")
    if gpu.total_memory < MIN_GPU_MEMORY:
        raise RuntimeError(f"GPU memory below 44 GiB: {gpu.total_memory}")
    capability = torch.cuda.get_device_capability(0)
    if f"{capability[0]}.{capability[1]}" != expected_arch:
        raise RuntimeError(f"GPU architecture mismatch: {capability}")
    return {
        "name": gpu.name,
        "memory_bytes": gpu.total_memory,
        "capability": list(capability),
        "torch_cuda": torch.version.cuda,
    }


def run_worker(name: str, command: list[str], run_dir: Path) -> None:
    import regex as re

    log = run_dir / f"{name}.log"
    started = time.monotonic()
    with log.open("wb") as output:
        try:
            result = subprocess.run(
                command,
                env=offline_env(),
                stdout=output,
                stderr=subprocess.STDOUT,
                timeout=45 * 60,
                check=False,
            )
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
    raw = log.read_bytes()
    if len(raw) > MAX_LOG_BYTES:
        raw = raw[-MAX_LOG_BYTES:]
    redacted = re.sub(
        rb"(?i)(bearer|token|password|secret)[=: ]+[^\s]+", rb"\1=[REDACTED]", raw
    )
    log.write_bytes(redacted)
    if code:
        raise RuntimeError(f"{name} failed with exit {code}; inspect private log")
    print(f"{name}: {time.monotonic() - started:.1f}s", flush=True)


def compare(run_dir: Path, names: list[str], captured: bool = False) -> dict:
    rows = [json.loads((run_dir / f"{name}.json").read_text()) for name in names]
    if any(row["status"] != "pass" for row in rows):
        raise ValueError("worker reported failure")
    if (
        len({(row["cases_sha256"], row["n_samples"], row["n_tokens"]) for row in rows})
        != 1
    ):
        raise ValueError("workers scored different cases or tokens")
    if captured:
        fingerprints = {
            (
                tuple(row["details"].get("captured_content_hw", [])),
                row["details"].get("captured_canvas_sha256"),
            )
            for row in rows
        }
        if len(fingerprints) != 1 or rows[0]["n_samples"] != 1:
            raise ValueError("captured canvas or content dimensions mismatch")
        content_hw, canvas_sha256 = fingerprints.pop()
        if content_hw != (17, 65) or not canvas_sha256:
            raise ValueError("captured canvas or content dimensions mismatch")
    if (
        rows[-2]["details"]["generated_token_ids"]
        != rows[-1]["details"]["generated_token_ids"]
    ):
        raise ValueError("vLLM first-token mismatch")
    diffs = {
        f"{names[0]}_vs_{name}": abs(rows[0]["ppl"] - row["ppl"]) / rows[0]["ppl"]
        for name, row in zip(names[1:], rows[1:])
    }
    if len(rows) == 3:
        diffs["off_vs_on"] = abs(rows[1]["ppl"] - rows[2]["ppl"]) / rows[1]["ppl"]
    if any(value >= 0.01 for value in diffs.values()):
        raise ValueError(f"PPL difference exceeds 1%: {diffs}")
    return {
        "status": "pass",
        "relative_differences": diffs,
        "n_samples": rows[0]["n_samples"],
        "n_tokens": rows[0]["n_tokens"],
        "ppl": dict(zip(names, (row["ppl"] for row in rows))),
    }


def classify(error: Exception, run_dir: Path, phase: str) -> str:
    log = run_dir / f"{phase}.log"
    diagnostic = str(error).lower()
    if log.exists():
        diagnostic += log.read_text(errors="replace")[-4000:].lower()
    for marker, category in (
        ("no space left", "storage_exhaustion"),
        ("cuda out of memory", "gpu_oom"),
        ("outofmemoryerror", "gpu_oom"),
        ("exit 124", "worker_timeout"),
        ("localentrynotfound", "offline_artifact_missing"),
        ("outgoing traffic has been disabled", "offline_artifact_missing"),
        ("unrecognized configuration", "checkpoint_loader_contract"),
        ("image digest mismatch", "staged_input_integrity"),
        ("different cases or tokens", "staged_input_integrity"),
        ("captured canvas or content dimensions mismatch", "staged_input_integrity"),
        ("first-token mismatch", "output_parity_mismatch"),
        ("ppl difference exceeds", "numerical_mismatch"),
    ):
        if marker in diagnostic:
            return category
    return "worker_execution_error"


def run(args: argparse.Namespace) -> None:
    cases_hash = verify_inputs()
    inventory = gpu_inventory(args.gpu_name, args.cuda_arch)
    run_dir = RESULTS / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir.mkdir(parents=True)
    write_json(
        run_dir / "config.json",
        {
            "image": args.image,
            "runtime_source_commit": args.source_commit,
            "harness_sha256": args.harness_sha256,
            "model_revision": REVISIONS["model"],
            "dataset_revision": REVISIONS["dataset"],
            "cases_sha256": cases_hash,
            "gpu": inventory,
            "suite": args.suite,
        },
    )
    names = ["off", "on"]
    if args.suite == "reference-ppl":
        names.insert(0, "reference")
    try:
        for name in names:
            phase = name
            worker = "hf_ppl_worker.py" if name == "reference" else "ppl_worker.py"
            command = [
                sys.executable,
                str(HARNESS / worker),
                "--model-dir",
                str(MODEL),
                "--dataset-dir",
                str(DATASET),
                "--output",
                str(run_dir / f"{name}.json"),
            ]
            if name != "reference":
                command += [
                    "--mm-device-do-normalize",
                    "true" if name == "on" else "false",
                ]
                if args.suite == "reference-ppl":
                    command.append("--skip-first-text-token")
                if args.suite == "content-hw":
                    command.append("--captured-content-hw")
            run_worker(name, command, run_dir)
        phase = "comparison"
        comparison = compare(run_dir, names, captured=args.suite == "content-hw")
        write_json(run_dir / "comparison.json", comparison)
        write_json(run_dir / "summary.json", comparison)
    except Exception as error:
        category = classify(error, run_dir, phase)
        write_json(
            run_dir / "summary.json",
            {
                "status": "error",
                "phase": phase,
                "classification": category,
                "error_type": type(error).__name__,
            },
        )
        write_json(
            run_dir / "rca.json",
            {
                "phase": phase,
                "classification": category,
                "next_checks": [
                    "inspect private worker log",
                    "inspect nvidia-smi and free disk space",
                    "check VM serial output and Spot preemption state",
                ],
            },
        )
        raise
    finally:
        write_json(
            run_dir / "manifest.json",
            {
                path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
                for path in run_dir.iterdir()
                if path.is_file()
            },
        )
        print(f"results: {run_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stage", "run"))
    parser.add_argument(
        "--suite", choices=("ppl", "reference-ppl", "content-hw"), default="ppl"
    )
    parser.add_argument("--gpu-name", default="RTX PRO 6000")
    parser.add_argument("--cuda-arch", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--harness-sha256", default="")
    args = parser.parse_args()
    stage() if args.mode == "stage" else run(args)


if __name__ == "__main__":
    main()
