# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real-CUDA checks for FULL graph executable reuse."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import torch

from vllm.v1.worker.gpu.cudagraph_exec_pool import FullCUDAGraphExecPool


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
    parser.add_argument("command", choices=("pool", "memory"))
    parser.add_argument("--mode", choices=("baseline", "templates", "reuse"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "pool":
        result = validate_pool(args.output)
    else:
        if args.mode is None:
            parser.error("memory requires --mode")
        result = measure_memory(args.mode, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
