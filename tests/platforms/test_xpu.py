# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

pytest.importorskip("vllm_xpu_kernels")

from vllm.platforms.xpu import XPUPlatform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig


@pytest.mark.parametrize(
    ("backend", "head_size", "block_size", "reason"),
    [
        pytest.param(
            AttentionBackendEnum.TRITON_ATTN,
            128,
            24,
            "block_size not supported",
            id="triton-block-size",
        ),
        pytest.param(
            AttentionBackendEnum.FLASH_ATTN,
            130,
            16,
            "head_size not supported",
            id="flash-head-size",
        ),
    ],
)
def test_xpu_dense_attention_rejects_unsupported_configuration(
    backend: AttentionBackendEnum,
    head_size: int,
    block_size: int,
    reason: str,
) -> None:
    selector_config = AttentionSelectorConfig(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=block_size,
    )

    with pytest.raises(ValueError, match=reason):
        XPUPlatform.get_attn_backend_cls(backend, selector_config)


def test_xpu_falls_back_from_invalid_flash_attention_configuration() -> None:
    selector_config = AttentionSelectorConfig(
        head_size=130,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=16,
    )

    backend_path = XPUPlatform.get_attn_backend_cls(None, selector_config)

    assert backend_path == AttentionBackendEnum.TRITON_ATTN.get_path()
