# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare fused contiguous row lookup to explicit document-relative positions."""

import bisect

import pytest
import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_out_of_place


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("inverse", [False, True])
def test_contiguous_positions_match_explicit_positions(inverse):
    boundaries = [0, 17, 17, 101, 155]
    start, rows = 80, 96
    cu = torch.tensor(boundaries, device="cuda", dtype=torch.int32)
    positions = [
        row - boundaries[bisect.bisect_right(boundaries, row) - 1] if row < boundaries[-1] else 0
        for row in range(start, start + rows)
    ]
    positions = torch.tensor(positions, device="cuda", dtype=torch.int32)
    source = torch.randn(rows, 2, 128, device="cuda", requires_grad=True)
    explicit = source.detach().clone().requires_grad_(True)
    phase = torch.randn(156, 64, device="cuda")
    cos, sin = phase.cos(), phase.sin()
    actual = fused_mla_rope_out_of_place(
        source,
        cos,
        sin,
        64,
        64,
        cu_seqlens_q=cu,
        inverse=inverse,
        remove_interleaving=True,
        thd_global_start=start,
    )
    expected = fused_mla_rope_out_of_place(
        explicit,
        cos,
        sin,
        64,
        64,
        cu_seqlens_q=cu,
        inverse=inverse,
        remove_interleaving=True,
        position_ids=positions,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grad = torch.randn_like(actual)
    actual_grad = torch.autograd.grad(actual, source, grad)[0]
    expected_grad = torch.autograd.grad(expected, explicit, grad)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
