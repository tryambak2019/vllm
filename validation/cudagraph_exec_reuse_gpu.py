# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-CUDA checks for FULL graph executable reuse."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from cudagraph_exec_reuse_science import (
    SCIENCE_ARMS,
    SCIENCE_LAUNCHES,
    SCIENCE_REPETITIONS,
    arm_spec,
    interpret_science,
)

from vllm.v1.worker.gpu.cudagraph_exec_pool import FullCUDAGraphExecPool

ISOLATION_LAYERS = (
    "raw-cuda-cpp",
    "cuda-python-direct",
    "pytorch-template-direct-launch",
    "pytorch-replay",
    "vllm-pool",
)
ISOLATION_LAUNCHES = 200
ISOLATION_REPETITIONS = 2
ISOLATION_ROWS = (1, 7, 31)


def _gpu_memory() -> dict[str, int]:
    free, total = torch.accelerator.get_memory_info()
    process = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        "free_bytes": free,
        "total_bytes": total,
        "process_mib": sum(int(row) for row in process.splitlines() if row.strip()),
    }


def _capture(rows: int, *, incompatible: bool = False, keep_graph: bool = True):
    value = torch.arange(rows * 256, device="cuda", dtype=torch.float32).reshape(
        rows, 256
    )
    output = torch.empty_like(value)
    for _ in range(3):
        output.copy_(value)
        output.mul_(0.5)
        if incompatible:
            output.add_(1)
    torch.accelerator.synchronize()

    graph = torch.cuda.CUDAGraph(keep_graph=keep_graph)
    with torch.cuda.graph(graph):
        output.copy_(value)
        output.mul_(0.5)
        if incompatible:
            output.add_(1)
    expected = value * 0.5 + int(incompatible)
    return graph, output, expected


def _assert_outputs(cases: dict[str, tuple[Any, torch.Tensor, torch.Tensor]]) -> None:
    torch.accelerator.synchronize()
    for key, (_, output, expected) in cases.items():
        torch.testing.assert_close(
            output, expected, msg=lambda msg, key=key: f"{key}: {msg}"
        )


def _check_outputs(
    cases: dict[str, tuple[Any, torch.Tensor, torch.Tensor]],
) -> dict[str, Any]:
    """Return exact correctness evidence without stopping the matrix."""
    torch.accelerator.synchronize()
    failures = {}
    for key, (_, output, expected) in cases.items():
        try:
            torch.testing.assert_close(output, expected)
        except AssertionError as error:
            failures[key] = str(error)
    return {"correct": not failures, "failures": failures}


def _update_exec(runtime: Any, graph_exec: int, graph: Any) -> None:
    error, info = runtime.cudaGraphExecUpdate(graph_exec, int(graph.raw_cuda_graph()))
    success = runtime.cudaGraphExecUpdateResult.cudaGraphExecUpdateSuccess
    if int(error) != 0 or getattr(info, "result", None) != success:
        raise RuntimeError(
            "cudaGraphExecUpdate failed: "
            f"error={int(error)}, result={getattr(info, 'result', None)}"
        )


def _isolation_order() -> list[int]:
    order = ([0, 1, 2] * 67)[:ISOLATION_LAUNCHES]
    random.Random(17).shuffle(order)
    return order


def _check_snapshots(
    snapshots: torch.Tensor,
    cases: list[tuple[Any, torch.Tensor, torch.Tensor]],
    order: list[int],
) -> dict[str, Any]:
    torch.accelerator.synchronize()
    actual = snapshots.cpu()
    expected = [case[2].flatten().cpu() for case in cases]
    mismatches = 0
    first_failure = None
    max_absolute_difference = 0.0
    for launch, target in enumerate(order):
        reference = expected[target]
        observed = actual[launch, : reference.numel()]
        difference = (observed - reference).abs()
        mismatch = difference != 0
        count = int(mismatch.sum())
        if not count:
            continue
        mismatches += count
        max_absolute_difference = max(max_absolute_difference, float(difference.max()))
        if first_failure is None:
            index = int(mismatch.nonzero()[0])
            first_failure = {
                "launch": launch,
                "template": target,
                "element": index,
                "actual": float(observed[index]),
                "expected": float(reference[index]),
            }
    return {
        "correct": mismatches == 0,
        "first_failure": first_failure,
        "launches": len(order),
        "max_absolute_difference": max_absolute_difference,
        "mismatches": mismatches,
        "order": order,
    }


def _run_pytorch_isolation(layer: str) -> dict[str, Any]:
    from cuda.bindings import runtime

    cases = [_capture(rows) for rows in ISOLATION_ROWS]
    owner = cases[0][0]
    external_exec = False
    if layer == "cuda-python-direct":
        flag_type = runtime.cudaGraphInstantiateFlags
        flags = int(flag_type.cudaGraphInstantiateFlagAutoFreeOnLaunch) | int(
            flag_type.cudaGraphInstantiateFlagUseNodePriority
        )
        error, graph_exec = runtime.cudaGraphInstantiateWithFlags(
            int(owner.raw_cuda_graph()), flags
        )
        if int(error) != 0:
            raise RuntimeError(f"cudaGraphInstantiateWithFlags failed: {int(error)}")
        graph_exec = int(graph_exec)
        external_exec = True
    elif layer != "vllm-pool":
        owner.instantiate()
        graph_exec = int(owner.raw_cuda_graph_exec())
    else:
        graph_exec = 0

    order = _isolation_order()
    max_size = max(case[1].numel() for case in cases)
    snapshots = torch.empty((len(order), max_size), device="cuda", dtype=torch.float32)
    stream = torch.cuda.current_stream()
    pool = None
    if layer == "vllm-pool":
        pool = FullCUDAGraphExecPool()
        for index, case in enumerate(cases):
            pool.register(index, case[0])
        if pool.num_groups != 1:
            raise RuntimeError(
                f"expected one compatibility group, got {pool.num_groups}"
            )

    try:
        for launch, target in enumerate(order):
            if pool is not None:
                pool.replay(target)
            else:
                if target:
                    _update_exec(runtime, graph_exec, cases[target][0])
                if layer in (
                    "cuda-python-direct",
                    "pytorch-template-direct-launch",
                ):
                    result = runtime.cudaGraphLaunch(graph_exec, stream.cuda_stream)
                    error = result[0] if isinstance(result, tuple) else result
                    if int(error) != 0:
                        raise RuntimeError(f"cudaGraphLaunch failed: {int(error)}")
                else:
                    owner.replay()
                if target:
                    _update_exec(runtime, graph_exec, owner)
            output = cases[target][1].flatten()
            snapshots[launch, : output.numel()].copy_(output)
        return {
            "layer": layer,
            "stream": int(stream.cuda_stream),
            **_check_snapshots(snapshots, cases, order),
        }
    finally:
        if pool is not None:
            pool.clear()
        if external_exec:
            with contextlib.suppress(Exception):
                runtime.cudaGraphExecDestroy(graph_exec)


def _run_raw_cuda_isolation() -> dict[str, Any]:
    binary = Path("/opt/vllm-validation/cudagraph_exec_update_raw")
    if not binary.is_file():
        raise RuntimeError(f"missing raw CUDA helper: {binary}")
    order = ",".join(map(str, _isolation_order()))
    result = subprocess.run(
        [str(binary), order], capture_output=True, text=True, timeout=60
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"raw CUDA helper failed ({result.returncode}): {result.stderr.strip()}"
        )
    evidence = json.loads(result.stdout)
    return {"layer": "raw-cuda-cpp", "returncode": result.returncode, **evidence}


def run_isolation_layer(layer: str) -> dict[str, Any]:
    torch.manual_seed(0)
    if layer == "raw-cuda-cpp":
        return _run_raw_cuda_isolation()
    return _run_pytorch_isolation(layer)


def isolate_update_layers(output: Path) -> dict[str, Any]:
    """Run each executable-update layer in a fresh process."""
    cases = []
    for repetition in range(ISOLATION_REPETITIONS):
        for layer in ISOLATION_LAYERS:
            case_output = output.with_name(f"{output.stem}-{repetition}-{layer}.json")
            started = time.perf_counter_ns()
            result = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "isolate-layer",
                    "--layer",
                    layer,
                    "--output",
                    str(case_output),
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            case = {
                "layer": layer,
                "repetition": repetition,
                "elapsed_ms": (time.perf_counter_ns() - started) / 1_000_000,
                "returncode": result.returncode,
                "stderr": result.stderr,
                "stdout": result.stdout,
            }
            if case_output.is_file():
                case["evidence"] = json.loads(case_output.read_text())
            cases.append(case)
    evidence = {
        "result": "completed",
        "launches_per_layer": ISOLATION_LAUNCHES,
        "repetitions": ISOLATION_REPETITIONS,
        "rows": ISOLATION_ROWS,
        "seed": 17,
        "cases": cases,
    }
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


def _science_order(targets: int) -> list[int]:
    order = ([*range(targets)] * (SCIENCE_LAUNCHES // targets + 1))[:SCIENCE_LAUNCHES]
    random.Random(17).shuffle(order)
    return order


def _ownership_observation(
    stage: str,
    cases: list[tuple[Any, torch.Tensor, torch.Tensor]],
    *,
    primary: Any | None = None,
    secondary: Any | None = None,
    pool: FullCUDAGraphExecPool | None = None,
) -> dict[str, Any]:
    free, total = torch.accelerator.get_memory_info()
    return {
        "stage": stage,
        "stream": int(torch.cuda.current_stream().cuda_stream),
        "free_bytes": free,
        "total_bytes": total,
        "allocated_bytes": torch.accelerator.memory_allocated(),
        "reserved_bytes": torch.accelerator.memory_reserved(),
        "raw_graph_handles": [int(case[0].raw_cuda_graph()) for case in cases],
        "output_data_ptrs": [case[1].data_ptr() for case in cases],
        "expected_data_ptrs": [case[2].data_ptr() for case in cases],
        "primary_exec_handle": (
            int(primary.raw_cuda_graph_exec()) if primary is not None else None
        ),
        "secondary_exec_handle": (
            int(secondary.raw_cuda_graph_exec()) if secondary is not None else None
        ),
        "pool_graphs": pool.num_graphs if pool is not None else 0,
        "pool_groups": pool.num_groups if pool is not None else 0,
    }


def _rejected_update_probe(graph_exec: int, graph: Any) -> dict[str, int]:
    from cuda.bindings import runtime

    error, info = runtime.cudaGraphExecUpdate(graph_exec, int(graph.raw_cuda_graph()))
    error = int(error)
    result = int(getattr(info, "result", -1))
    success = int(runtime.cudaGraphExecUpdateResult.cudaGraphExecUpdateSuccess)
    update_failure = int(runtime.cudaError_t.cudaErrorGraphExecUpdateFailure)
    if error not in (0, update_failure):
        raise RuntimeError(f"incompatible update probe returned CUDA error {error}")
    if error == 0 and result == success:
        raise RuntimeError("incompatible update probe unexpectedly succeeded")
    return {
        "cuda_error": error,
        "update_failure_error": update_failure,
        "update_result": result,
        "success_result": success,
    }


def run_science_arm(arm_id: str) -> dict[str, Any]:
    """Run one condition in a fresh process with a snapshot after every launch."""
    torch.manual_seed(0)
    spec = arm_spec(arm_id)
    rows = [1, 7, 31]
    if spec["fourth_template"] == "compatible":
        rows.append(15)
    cases = [_capture(value) for value in rows[: spec["compatible_templates"]]]
    if spec["fourth_template"] == "incompatible":
        cases.append(_capture(7, incompatible=True))

    observations = [_ownership_observation("captured", cases)]
    primary = None
    secondary = None
    pool = None
    probe = None
    if spec["pool"]:
        pool = FullCUDAGraphExecPool()
        for index, case in enumerate(cases):
            pool.register(index, case[0])
        if pool.num_groups != 2:
            raise RuntimeError(
                f"historical arm expected two groups, got {pool.num_groups}"
            )
    else:
        primary = cases[0][0]
        primary.instantiate()
        if spec["rejected_probe"]:
            probe = _rejected_update_probe(
                int(primary.raw_cuda_graph_exec()), cases[-1][0]
            )
        if spec["second_exec"]:
            secondary = cases[-1][0]
            secondary.instantiate()
    observations.append(
        _ownership_observation(
            "prepared",
            cases,
            primary=primary,
            secondary=secondary,
            pool=pool,
        )
    )

    targets = len(cases) if spec["pool"] else min(3, len(cases))
    order = _science_order(targets)
    snapshots = torch.empty(
        (len(order), max(case[1].numel() for case in cases)),
        device="cuda",
        dtype=torch.float32,
    )
    from cuda.bindings import runtime

    try:
        for launch, target in enumerate(order):
            if pool is not None:
                pool.replay(target)
            else:
                if primary is None:
                    raise RuntimeError("direct science arm has no primary executable")
                graph_exec = int(primary.raw_cuda_graph_exec())
                if target:
                    _update_exec(runtime, graph_exec, cases[target][0])
                primary.replay()
                if target:
                    _update_exec(runtime, graph_exec, primary)
            output = cases[target][1].flatten()
            snapshots[launch, : output.numel()].copy_(output)
        snapshot_evidence = _check_snapshots(snapshots, cases, order)
        observations.append(
            _ownership_observation(
                "completed",
                cases,
                primary=primary,
                secondary=secondary,
                pool=pool,
            )
        )
        return {
            "status": "completed",
            "arm": arm_id,
            "spec": spec,
            "rejected_probe": probe,
            "ownership": observations,
            "snapshots": snapshot_evidence,
        }
    finally:
        if pool is not None:
            pool.clear()


def resolve_science(output: Path) -> dict[str, Any]:
    """Run the eight-arm matrix in fresh processes and interpret it mechanically."""
    cases = []
    for repetition in range(SCIENCE_REPETITIONS):
        for spec in SCIENCE_ARMS:
            arm_id = spec["id"]
            case_output = output.with_name(
                f"{output.stem}-{repetition}-arm-{arm_id}.json"
            )
            started = time.perf_counter_ns()
            result = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "science-arm",
                    "--arm",
                    arm_id,
                    "--output",
                    str(case_output),
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            case = {
                "arm": arm_id,
                "repetition": repetition,
                "elapsed_ms": (time.perf_counter_ns() - started) / 1_000_000,
                "returncode": result.returncode,
                "stderr": result.stderr,
                "stdout": result.stdout,
            }
            if case_output.is_file():
                case["evidence"] = json.loads(case_output.read_text())
            cases.append(case)
    interpretation = interpret_science(cases)
    evidence = {
        "result": "completed",
        "arms": list(SCIENCE_ARMS),
        "launches_per_arm": SCIENCE_LAUNCHES,
        "repetitions": SCIENCE_REPETITIONS,
        "seed": 17,
        "cases": cases,
        "interpretation": interpretation,
    }
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


def _run_diagnostic_case(
    name: str,
    expectation: str,
    function: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter_ns()
    try:
        result = function()
        return {
            "name": name,
            "expectation": expectation,
            "status": "completed",
            "elapsed_ms": (time.perf_counter_ns() - started) / 1_000_000,
            **result,
        }
    except BaseException as error:
        with contextlib.suppress(Exception):
            torch.accelerator.synchronize()
        return {
            "name": name,
            "expectation": expectation,
            "status": "error",
            "elapsed_ms": (time.perf_counter_ns() - started) / 1_000_000,
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }


def _same_template_control() -> dict[str, Any]:
    case = _capture(31)
    graph = case[0]
    graph.instantiate()
    for _ in range(200):
        graph.replay()
    return {"replays": 200, **_check_outputs({"target": case})}


def _single_update_control(*, restore_immediately: bool) -> dict[str, Any]:
    from cuda.bindings import runtime

    canonical = _capture(1)
    target_rows = 16_384
    target = _capture(target_rows)
    owner = canonical[0]
    owner.instantiate()
    graph_exec = int(owner.raw_cuda_graph_exec())
    _update_exec(runtime, graph_exec, target[0])
    owner.replay()
    if restore_immediately:
        _update_exec(runtime, graph_exec, canonical[0])
    result = _check_outputs({"target": target})
    if not restore_immediately:
        _update_exec(runtime, graph_exec, canonical[0])
    return {
        "restore_immediately": restore_immediately,
        "target_rows": target_rows,
        **result,
    }


def _synchronized_restore_control() -> dict[str, Any]:
    from cuda.bindings import runtime

    canonical = _capture(1)
    target = _capture(31)
    owner = canonical[0]
    owner.instantiate()
    graph_exec = int(owner.raw_cuda_graph_exec())
    for _ in range(50):
        _update_exec(runtime, graph_exec, target[0])
        owner.replay()
        torch.accelerator.synchronize()
        _update_exec(runtime, graph_exec, canonical[0])
        owner.replay()
        torch.accelerator.synchronize()
    return {
        "replays": 100,
        "host_synchronizations": 100,
        **_check_outputs({"canonical": canonical, "target": target}),
    }


def _production_pool_stress() -> dict[str, Any]:
    cases = {
        "canonical": _capture(1),
        "compatible-a": _capture(7),
        "compatible-b": _capture(31),
        "incompatible": _capture(7, incompatible=True),
    }
    pool = FullCUDAGraphExecPool()
    for key, (graph, _, _) in cases.items():
        pool.register(key, graph)
    order = list(cases) * 50
    random.Random(17).shuffle(order)
    for key in order:
        pool.replay(key)
    return {
        "replays": len(order),
        "groups": pool.num_groups,
        **_check_outputs(cases),
    }


def _two_slot_event_experiment() -> dict[str, Any]:
    from cuda.bindings import runtime

    target_rows = [8_192, 16_384]
    owners = [_capture(1), _capture(2)]
    targets = [_capture(rows) for rows in target_rows]
    slots = []
    for owner, _, _ in owners:
        owner.instantiate()
        slots.append(
            {
                "owner": owner,
                "graph_exec": int(owner.raw_cuda_graph_exec()),
                "event": None,
            }
        )

    forced_waits = 0
    launches = 200
    target_order = [0, 1] * (launches // 2)
    random.Random(23).shuffle(target_order)
    for index, target_index in enumerate(target_order):
        slot = slots[index % len(slots)]
        event = slot["event"]
        if event is not None and not event.query():
            forced_waits += 1
            event.synchronize()
        target = targets[target_index]
        _update_exec(runtime, slot["graph_exec"], target[0])
        slot["owner"].replay()
        event = torch.cuda.Event()
        event.record()
        slot["event"] = event

    result = _check_outputs(
        {f"target-{index}": target for index, target in enumerate(targets)}
    )
    return {
        "replays": launches,
        "slots": len(slots),
        "target_rows": target_rows,
        "forced_host_waits": forced_waits,
        "forced_host_wait_rate": forced_waits / launches,
        **result,
    }


def diagnose_replay_lifetime(output: Path) -> dict[str, Any]:
    """Isolate executable-update lifetime assumptions with real CUDA."""
    torch.manual_seed(0)
    cases = [
        _run_diagnostic_case(
            "same-template-control",
            "correct; proves ordinary asynchronous replay is sound",
            _same_template_control,
        ),
        _run_diagnostic_case(
            "single-update-no-restore",
            "correct; isolates update and launch from subsequent mutation",
            lambda: _single_update_control(restore_immediately=False),
        ),
        _run_diagnostic_case(
            "single-update-immediate-restore",
            "suspected corruption; isolates the production restore ordering",
            lambda: _single_update_control(restore_immediately=True),
        ),
        _run_diagnostic_case(
            "synchronized-restore-control",
            "correct, but unacceptable as a production steady-state fix",
            _synchronized_restore_control,
        ),
        _run_diagnostic_case(
            "production-pool-stress",
            "suspected corruption under the current production abstraction",
            _production_pool_stress,
        ),
        _run_diagnostic_case(
            "two-slot-event-experiment",
            "correct; forced waits quantify whether two slots avoid blocking",
            _two_slot_event_experiment,
        ),
    ]
    evidence = {
        "result": "completed",
        "question": (
            "Can cudaGraphExecUpdate safely mutate a shared executable before "
            "an asynchronous launch using it has completed?"
        ),
        "cases": cases,
    }
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


def validate_pool(output: Path) -> dict[str, Any]:
    """Exercise the production pool with real PyTorch and CUDA graph objects."""
    torch.manual_seed(0)
    cases = {
        "canonical": _capture(1),
        "compatible-a": _capture(7),
        "compatible-b": _capture(31),
        "incompatible": _capture(7, incompatible=True),
    }
    pool = FullCUDAGraphExecPool()
    for key, (graph, _, _) in cases.items():
        pool.register(key, graph)

    if pool.num_graphs != 4 or not 1 < pool.num_groups < pool.num_graphs:
        raise RuntimeError(
            f"unexpected grouping: graphs={pool.num_graphs}, groups={pool.num_groups}"
        )
    initial_groups = pool.num_groups

    order = list(cases) * 50
    random.Random(17).shuffle(order)
    started = time.perf_counter_ns()
    for key in order:
        pool.replay(key)
    enqueue_ns = time.perf_counter_ns() - started
    _assert_outputs(cases)

    # Drop registrations and graph handles immediately after an asynchronous
    # launch, then synchronize and prove a fresh capture can register and run.
    pool.replay("compatible-b")
    pool.clear()
    for graph, _, _ in cases.values():
        graph.reset()
    torch.accelerator.synchronize()

    recaptured = {
        "canonical": _capture(2),
        "compatible": _capture(19),
    }
    replacement = FullCUDAGraphExecPool()
    for key, (graph, _, _) in recaptured.items():
        replacement.register(key, graph)
    replacement.replay("compatible")
    replacement.replay("canonical")
    _assert_outputs(recaptured)

    evidence = {
        "result": "completed",
        "initial_graphs": 4,
        "initial_groups": initial_groups,
        "randomized_replays": len(order),
        "host_enqueue_us_per_replay": enqueue_ns / len(order) / 1_000,
        "recaptured_graphs": replacement.num_graphs,
        "recaptured_groups": replacement.num_groups,
        "asynchronous_clear_and_recapture": True,
    }
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    return evidence


def measure_memory(mode: str, output: Path) -> dict[str, Any]:
    """Measure one ownership strategy in a fresh process."""
    torch.manual_seed(0)
    before = _gpu_memory()
    cases = [_capture(rows, keep_graph=mode != "baseline") for rows in range(1, 33)]
    pool = None
    if mode == "reuse":
        pool = FullCUDAGraphExecPool()
        for index, (graph, _, _) in enumerate(cases):
            pool.register(index, graph)
    elif mode not in ("baseline", "templates"):
        raise ValueError(f"unknown mode: {mode}")
    torch.accelerator.synchronize()
    after = _gpu_memory()
    evidence = {
        "mode": mode,
        "captured_graphs": len(cases),
        "instantiated_execs": (
            pool.num_groups
            if pool is not None
            else (len(cases) if mode == "baseline" else 0)
        ),
        "before": before,
        "after": after,
        "free_bytes_consumed": before["free_bytes"] - after["free_bytes"],
        "process_mib_added": after["process_mib"] - before["process_mib"],
    }
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    if pool is not None:
        pool.clear()
    for graph, _, _ in cases:
        with contextlib.suppress(Exception):
            graph.reset()
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=(
            "pool",
            "memory",
            "diagnose",
            "isolate",
            "isolate-layer",
            "science",
            "science-arm",
        ),
    )
    parser.add_argument("--mode", choices=("baseline", "templates", "reuse"))
    parser.add_argument("--layer", choices=ISOLATION_LAYERS)
    parser.add_argument("--arm", choices=tuple(spec["id"] for spec in SCIENCE_ARMS))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pool":
        result = validate_pool(args.output)
    elif args.command == "diagnose":
        result = diagnose_replay_lifetime(args.output)
    elif args.command == "isolate":
        result = isolate_update_layers(args.output)
    elif args.command == "isolate-layer":
        if args.layer is None:
            parser.error("isolate-layer requires --layer")
        try:
            result = run_isolation_layer(args.layer)
        except BaseException as error:
            result = {
                "layer": args.layer,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif args.command == "science":
        result = resolve_science(args.output)
    elif args.command == "science-arm":
        if args.arm is None:
            parser.error("science-arm requires --arm")
        try:
            result = run_science_arm(args.arm)
        except BaseException as error:
            result = {
                "arm": args.arm,
                "status": "error",
                "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc(),
            }
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    else:
        if args.mode is None:
            parser.error("memory requires --mode")
        result = measure_memory(args.mode, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
