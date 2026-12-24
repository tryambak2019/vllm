# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the shared validator inside an offline G4 Spot container."""

import json
import os
import sys
from pathlib import Path

from production_runtime import validate


def main(mode: str) -> None:
    if os.environ.get("VLLM_GCP_GPU_APPROVED") != "1":
        raise RuntimeError("GPU allocation requires VLLM_GCP_GPU_APPROVED=1")
    if mode.startswith("ppl-") and os.environ.get("VLLM_PPL_REVIEWER_REQUESTED") != "1":
        raise RuntimeError("PPL requires VLLM_PPL_REVIEWER_REQUESTED=1")
    result = validate(
        mode,
        Path("/root/.cache/huggingface"),
        Path("/results"),
        os.environ["VLLM_IMAGE"],
        "gcp-g4-spot",
        (12, 0),
        88,
        4,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
