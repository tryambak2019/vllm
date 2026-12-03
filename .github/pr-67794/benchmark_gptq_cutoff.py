#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark forced GPTQ fused or reconstruct paths across the cutoff."""

import argparse
import importlib.metadata
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
from flashinfer.testing import bench_gpu_time_with_cupti

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_quantized_values_into_int32,
)
from vllm.scalar_type import scalar_types


def gpu_state() -> dict[str, str]:
    fields = (
        "name,uuid,driver_version,pstate,clocks.current.sm,clocks.max.sm,"
        "power.draw,power.limit,power.default_limit,temperature.gpu"
    )
    output = subprocess.check_output(
        [
            "nvidia-smi",
            f"--query-gpu={fields}",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    values = [value.strip() for value in output.split(",")]
    return dict(zip(fields.split(","), values, strict=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--variant", choices=("fused", "reconstruct"), required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--extension-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ramp-seconds", type=float, default=60.0)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()

    size_k, size_n, group_size = 4096, 4096, 128
    size_ms = (32, 50, 64)
    torch.manual_seed(20261203)
    q = torch.randint(0, 16, (size_k, size_n), dtype=torch.int32, device="cuda")
    scales = (
        torch.rand(size_k // group_size, size_n, device="cuda") * 0.02 + 0.001
    ).to(torch.float16)
    zeros = torch.full(
        (size_k // group_size, size_n),
        scalar_types.uint4b8.bias - 1,
        dtype=torch.int32,
        device="cuda",
    )
    qweight = pack_quantized_values_into_int32(
        q, scalar_types.uint4b8, packed_dim=0
    ).contiguous()
    qzeros = pack_quantized_values_into_int32(zeros, scalar_types.uint4b8, packed_dim=1)
    ops.gptq_shuffle(qweight, 4)
    inputs = {
        size_m: torch.randn(size_m, size_k, device="cuda", dtype=torch.float16)
        for size_m in size_ms
    }

    def run(
        input_x: torch.Tensor,
        input_qweight: torch.Tensor = qweight,
        input_qzeros: torch.Tensor = qzeros,
        input_scales: torch.Tensor = scales,
    ) -> torch.Tensor:
        return ops.gptq_gemm(
            input_x,
            input_qweight,
            input_qzeros,
            input_scales,
            True,
            False,
            4,
        )

    weight = (q.float() - scalar_types.uint4b8.bias) * scales.float().repeat_interleave(
        group_size, 0
    )
    correctness = {}
    for size_m, input_x in inputs.items():
        output = run(input_x).float()
        reference = input_x.float() @ weight
        rel_l2 = ((output - reference).norm() / reference.norm()).item()
        if rel_l2 >= 0.01:
            raise RuntimeError(f"M={size_m} relative L2 {rel_l2} exceeds 0.01")
        correctness[size_m] = rel_l2
    del output, reference, weight, q
    torch.accelerator.empty_cache()

    state_before_ramp = gpu_state()
    ramp_input = inputs[max(size_ms)]
    ramp_start = time.monotonic()
    ramp_calls = 0
    while time.monotonic() - ramp_start < args.ramp_seconds:
        for _ in range(100):
            run(ramp_input)
        torch.accelerator.synchronize()
        ramp_calls += 100

    state_before_timing = gpu_state()
    from cupti import cupti  # noqa: F401

    cupti_version = importlib.metadata.version("cupti-python")
    if int(cupti_version.split(".")[0]) < 13:
        raise RuntimeError(f"cupti-python {cupti_version} is older than 13")

    results = []
    for size_m, input_x in inputs.items():
        trials_us = [
            statistics.median(
                bench_gpu_time_with_cupti(
                    run,
                    use_cuda_graph=True,
                    cold_l2_cache=True,
                    dry_run_iters=10,
                    input_args=(input_x, qweight, qzeros, scales),
                    repeat_iters=args.repeat,
                )
            )
            * 1000
            for _ in range(args.trials)
        ]
        median_us = statistics.median(trials_us)
        minimum_bytes = (
            input_x.numel() * input_x.element_size()
            + qweight.numel() * qweight.element_size()
            + qzeros.numel() * qzeros.element_size()
            + scales.numel() * scales.element_size()
            + size_m * size_n * 2
        )
        results.append(
            {
                "shape": {
                    "m": size_m,
                    "k": size_k,
                    "n": size_n,
                    "group_size": group_size,
                    "bits": 4,
                },
                "correctness": {
                    "relative_l2": correctness[size_m],
                    "limit": 0.01,
                },
                "timing": {
                    "median_us": median_us,
                    "trials_us": trials_us,
                    "minimum_effective_gbps": minimum_bytes / (median_us * 1000),
                },
            }
        )

    result = {
        "label": args.label,
        "variant": args.variant,
        "commit": args.commit,
        "extension_sha256": args.extension_sha256,
        "results": results,
        "protocol": {
            "method": "FlashInfer CUPTI, CUDA graph, cold L2",
            "repeat_iters": args.repeat,
            "trials": args.trials,
            "ramp_seconds": args.ramp_seconds,
            "ramp_calls": ramp_calls,
        },
        "environment": {
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cupti_python": cupti_version,
            "device": str(torch.accelerator.current_accelerator()),
            "before_ramp": state_before_ramp,
            "before_timing": state_before_timing,
            "after_timing": gpu_state(),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
