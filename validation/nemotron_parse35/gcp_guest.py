# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the pinned Parse 3.5 PPL workers in a validation container."""

import argparse
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from contextlib import suppress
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


def worker_env(offline: bool = True) -> dict[str, str]:
    blocked = ("TOKEN", "SECRET", "PASSWORD", "AUTH", "API_KEY", "ACCESS_KEY")
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(word in key.upper() for word in blocked)
    }
    if offline:
        env.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1"
        )
    else:
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            env.pop(key, None)
    return env


def new_attempt(mode: str, args: argparse.Namespace) -> Path:
    directory = RESULTS / f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{mode}"
    directory.mkdir(parents=True)
    write_json(
        directory / "config.json",
        {
            "mode": mode,
            "image": args.image,
            "runtime_source_commit": args.source_commit,
            "harness_sha256": args.harness_sha256,
            "suite": args.suite if mode == "run" else None,
            "model_revision": REVISIONS["model"],
            "dataset_revision": REVISIONS["dataset"],
        },
    )
    return directory


def finish_attempt(run_dir: Path) -> None:
    write_json(
        run_dir / "manifest.json",
        {
            path.name: {"bytes": path.stat().st_size, "sha256": digest(path)}
            for path in run_dir.iterdir()
            if path.is_file() and path.name != "manifest.json"
        },
    )
    print(f"results: {run_dir}", flush=True)


def record_failure(run_dir: Path, phase: str, error: Exception) -> None:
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
                "inspect private phase and preflight logs",
                "inspect GPU inventory and free disk space",
                "check provider lifecycle and system logs",
            ],
        },
    )


def model_file_digests() -> dict[str, str]:
    files = {}
    for path in sorted(MODEL.rglob("*")):
        if path.is_dir():
            continue
        relative = path.relative_to(MODEL)
        if relative.parts[0] == ".cache" or path.name in (
            ".parse35-model.json",
            ".parse35-files.json",
        ):
            continue
        if not path.is_file() or not path.resolve().is_relative_to(MODEL.resolve()):
            raise ValueError("model file path is invalid")
        files[str(relative)] = digest(path)
    if not files:
        raise ValueError("model files are missing")
    return files


def stage(args: argparse.Namespace) -> None:
    run_dir = new_attempt("stage", args)
    phases = []
    phase = "download"
    try:
        scripts = (
            [("ci_cache", "ci_inputs.py")]
            if args.suite == "ci"
            else [("download", "download_inputs.py"), ("prepare", "stage_inputs.py")]
        )
        for phase, script in scripts:
            phases.append(
                run_worker(
                    phase,
                    [sys.executable, str(HARNESS / script)],
                    run_dir,
                    offline=False,
                )
            )
        if args.suite == "ci":
            phase = "ci_offline_check"
            phases.append(
                run_worker(
                    phase,
                    [sys.executable, str(HARNESS / "ci_inputs.py"), "--offline-check"],
                    run_dir,
                )
            )
            write_json(
                run_dir / "summary.json",
                {
                    "status": "pass",
                    "ci_inputs": json.loads((DATASET / "ci-inputs.json").read_text()),
                    "phases": phases,
                },
            )
            return
        phase = "model_manifest"
        write_json(MODEL / ".parse35-files.json", model_file_digests())
        phase = "verify_inputs"
        cases_hash = verify_inputs()
        write_json(
            run_dir / "summary.json",
            {"status": "pass", "cases_sha256": cases_hash, "phases": phases},
        )
    except Exception as error:
        record_failure(run_dir, phase, error)
        raise
    finally:
        finish_attempt(run_dir)


def verify_inputs() -> str:
    model = json.loads((MODEL / ".parse35-model.json").read_text())
    expected_files = json.loads((MODEL / ".parse35-files.json").read_text())
    if expected_files != model_file_digests():
        raise ValueError("model file digest mismatch")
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
    name = gpu.name.lower().removeprefix("nvidia ")
    wanted = expected.lower().removeprefix("nvidia ")
    matches = name == wanted if wanted in {"a40", "l40", "l40s"} else wanted in name
    if not matches:
        raise RuntimeError(f"GPU type mismatch: {gpu.name}")
    minimum = 72 * 1024**3 if wanted == "a100" else MIN_GPU_MEMORY
    if gpu.total_memory < minimum:
        raise RuntimeError(f"GPU memory below {minimum} bytes: {gpu.total_memory}")
    capability = torch.cuda.get_device_capability(0)
    if f"{capability[0]}.{capability[1]}" != expected_arch:
        raise RuntimeError(f"GPU architecture mismatch: {capability}")
    return {
        "name": gpu.name,
        "memory_bytes": gpu.total_memory,
        "capability": list(capability),
        "torch_cuda": torch.version.cuda,
    }


def run_worker(
    name: str, command: list[str], run_dir: Path, offline: bool = True
) -> dict:
    import regex as re

    log = run_dir / f"{name}.log"
    started = time.monotonic()
    with log.open("w+b", buffering=0) as output:
        process = subprocess.Popen(
            command,
            env=worker_env(offline),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        assert process.stdout is not None
        deadline = started + 40 * 60
        timed_out = False
        try:
            while True:
                remaining = deadline - time.monotonic()
                if (
                    remaining <= 0
                    or not select.select([process.stdout], [], [], remaining)[0]
                ):
                    timed_out = True
                    break
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    break
                output.write(chunk)
                if output.tell() > 2 * MAX_LOG_BYTES:
                    output.seek(-MAX_LOG_BYTES, os.SEEK_END)
                    tail = output.read()
                    output.seek(0)
                    output.write(tail)
                    output.truncate()
        except BaseException:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
        finally:
            process.stdout.close()
        if timed_out:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        code = 124 if timed_out else process.wait()
    raw = log.read_bytes()
    if len(raw) > MAX_LOG_BYTES:
        raw = raw[-MAX_LOG_BYTES:]
    redacted = re.sub(
        rb"(?i)(bearer|token|password|secret)[=: ]+[^\s]+", rb"\1=[REDACTED]", raw
    )
    log.write_bytes(redacted[-MAX_LOG_BYTES:])
    if code:
        raise RuntimeError(f"{name} failed with exit {code}; inspect private log")
    result = {
        "phase": name,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "exit_code": code,
        "timed_out": timed_out,
        "log": log.name,
    }
    print(f"{name}: {result['elapsed_seconds']:.1f}s", flush=True)
    return result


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
    if isinstance(error, FileNotFoundError):
        return "offline_artifact_missing"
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
        ("model file digest mismatch", "staged_input_integrity"),
        ("model file path is invalid", "staged_input_integrity"),
        ("revision mismatch", "staged_input_integrity"),
        ("case manifest", "staged_input_integrity"),
        ("different cases or tokens", "staged_input_integrity"),
        ("captured canvas or content dimensions mismatch", "staged_input_integrity"),
        ("first-token mismatch", "output_parity_mismatch"),
        ("ppl difference exceeds", "numerical_mismatch"),
        ("exactly one cuda device", "gpu_inventory_mismatch"),
        ("gpu architecture mismatch", "gpu_inventory_mismatch"),
        ("gpu memory below", "gpu_inventory_mismatch"),
    ):
        if marker in diagnostic:
            return category
    return "worker_execution_error"


def run(args: argparse.Namespace) -> None:
    run_dir = new_attempt("run", args)
    phases = []
    names = ["off", "on"]
    if args.suite == "reference-ppl":
        names.insert(0, "reference")
    phase = "verify_inputs"
    try:
        if args.suite == "ci":
            phase = "verify_ci_inputs"
            phases.append(
                run_worker(
                    phase,
                    [sys.executable, str(HARNESS / "ci_inputs.py"), "--offline-check"],
                    run_dir,
                )
            )
            ci_inputs = json.loads((DATASET / "ci-inputs.json").read_text())
        else:
            cases_hash = verify_inputs()
        phase = "gpu_inventory"
        inventory = gpu_inventory(args.gpu_name, args.cuda_arch)
        config = json.loads((run_dir / "config.json").read_text())
        config["gpu"] = inventory
        if args.suite == "ci":
            config["ci_inputs"] = ci_inputs
        else:
            config["cases_sha256"] = cases_hash
        write_json(run_dir / "config.json", config)
        if args.suite == "ci":
            for name, target in (
                (
                    "ci_ppl",
                    (
                        "tests/models/multimodal/generation_ppl_test/"
                        "test_nemotron_parse35.py"
                    ),
                ),
                (
                    "ci_content_hw",
                    (
                        "tests/models/multimodal/generation/"
                        "test_nemotron_parse_35.py::"
                        "test_captured_content_hw_matches_host_normalization"
                    ),
                ),
            ):
                phase = name
                phases.append(
                    run_worker(
                        name,
                        [sys.executable, "-m", "pytest", "-q", "-s", target],
                        run_dir,
                    )
                )
            write_json(
                run_dir / "summary.json",
                {"status": "pass", "ci_inputs": config["ci_inputs"], "phases": phases},
            )
            return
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
            phases.append(run_worker(name, command, run_dir))
        phase = "comparison"
        comparison = compare(run_dir, names, captured=args.suite == "content-hw")
        write_json(run_dir / "comparison.json", comparison)
        write_json(run_dir / "summary.json", {**comparison, "phases": phases})
    except Exception as error:
        record_failure(run_dir, phase, error)
        raise
    finally:
        finish_attempt(run_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("stage", "run"))
    parser.add_argument(
        "--suite", choices=("ppl", "reference-ppl", "content-hw", "ci"), default="ppl"
    )
    parser.add_argument("--gpu-name", default="RTX PRO 6000")
    parser.add_argument("--cuda-arch", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--harness-sha256", default="")
    args = parser.parse_args()
    stage(args) if args.mode == "stage" else run(args)


if __name__ == "__main__":
    main()
