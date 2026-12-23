# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure logging and RCA controls for the Parse 3.5 validation harness."""

from typing import Any

PUBLIC_EXECUTION_FIELDS = (
    "phase",
    "returncode",
    "timed_out",
    "elapsed_seconds",
    "log",
    "log_bytes",
    "log_truncated",
)


def classify(result: dict[str, Any]) -> str:
    text = "\n".join(result.get("_diagnostic_tail", [])).lower()
    if "out of memory" in text or "cuda oom" in text:
        return "gpu_out_of_memory"
    if "no space left" in text:
        return "storage_exhausted"
    if result.get("timed_out"):
        return "timeout"
    if (
        "localentrynotfounderror" in text
        or "outgoing traffic has been disabled" in text
    ):
        return "offline_artifact_missing"
    if "image digest mismatch" in text or "pinned inputs are not staged" in text:
        return "staged_input_integrity"
    if "device-normalize=" in text and "resolved to" in text:
        return "normalization_flag_contract"
    if "prompt logprobs" in text:
        return "prompt_logprob_contract"
    if "error loading model" in text or "failed to load" in text:
        return "checkpoint_load_error"
    if "mismatched token" in text or "logprobs not close" in text:
        return "output_parity_mismatch"
    return "test_execution_error"


def public_execution(result: dict[str, Any]) -> dict[str, Any]:
    return {key: result[key] for key in PUBLIC_EXECUTION_FIELDS if key in result}


def next_checks(classification: str) -> list[str]:
    checks = {
        "gpu_out_of_memory": [
            "confirm the L40S reports at least 44 GiB binary device memory",
            "inspect model and KV-cache allocations before changing the 0.7 budget",
        ],
        "normalization_flag_contract": [
            "inspect SupportsMultiModal.supports_mm_device_do_normalize",
            "confirm the requested flag reaches MultiModalConfig",
        ],
        "prompt_logprob_contract": [
            "compare expanded prompt token counts in flag-on and flag-off modes",
            "confirm only the leading image placeholder token is excluded",
        ],
        "output_parity_mismatch": [
            "compare raw uint8 and host-normalized patches before RADIO projection",
            "compare image_sizes and content_sizes for the first divergent page",
            "inspect the first divergent prompt logprob and generated token",
        ],
        "offline_artifact_missing": [
            "confirm the staged local model path is passed to every loader",
            "rerun the networkless staged-input verifier before allocating a GPU",
        ],
        "checkpoint_load_error": [
            "confirm the pinned model and executable-module hashes",
            "reproduce the load in the networkless CPU verifier",
        ],
    }
    return checks.get(
        classification,
        [
            "confirm image, source, model, and dataset digests",
            "inspect the private bounded log before spending another GPU allocation",
        ],
    )
