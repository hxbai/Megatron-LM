# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare CuTe compaction against the tensor reference, including halo gradients."""

import math

import pytest
import torch

from megatron.core.ops.attention.csa import thd_layout_kernels as kernels
from megatron.core.transformer.experimental_attention_variant.csa_utils import packed_layout

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not kernels._CUTE_AVAILABLE, reason="requires CUDA and CuTeDSL"
)


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("global_start", [0, 512])
def test_compaction_matches_reference(ratio, global_start):
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")
    x = torch.randn(512, 1, 16, device="cuda", requires_grad=True)
    halo = torch.randn(128, 1, 16, device="cuda", requires_grad=True)
    d_comp = 8 if ratio == 4 else ratio
    alignment = 32 // math.gcd(32, ratio)
    capacity = max(1, (512 + d_comp) // ratio)
    capacity = (capacity + alignment - 1) // alignment * alignment
    actual = kernels.CompressorInputCompact.apply(
        x, halo, cu, global_start, ratio, d_comp, capacity, 2
    )
    expected = packed_layout._compact_compressor_input(
        x, halo, cu, global_start, ratio, d_comp, capacity, 2
    )
    for a, b in zip((actual[0], actual[1], actual[2], actual[5], actual[6]), expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    gradient = torch.randn_like(actual[0])
    actual_grads = torch.autograd.grad(actual[0], (x, halo), gradient, retain_graph=True)
    expected_grads = torch.autograd.grad(expected[0], (x, halo), gradient)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("ratio", [4, 128])
@pytest.mark.parametrize("for_indexer_loss", [False, True])
def test_final_indices_match_tensor_reference(ratio, for_indexer_loss):
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")
    hidden = torch.zeros(512, 1, 16, device="cuda")
    halo = torch.zeros(128, 1, 16, device="cuda")
    d_comp = 8 if ratio == 4 else ratio
    alignment = 32 // math.gcd(32, ratio)
    capacity = ((512 + d_comp) // ratio + alignment - 1) // alignment * alignment
    compact = packed_layout._compact_compressor_input(
        hidden, halo, cu, 512, ratio, d_comp, capacity, 2
    )
    kwargs = dict(
        cu_seqlens_compressed=compact[-2],
        seq_to_rank_row=compact[-1],
        compressed_rows=capacity * 2,
        for_indexer_loss=for_indexer_loss,
        output_alignment=128,
    )
    selected = (
        torch.tensor([0, 1, -1], dtype=torch.int32, device="cuda").expand(512, 3).contiguous()
    )
    args = (cu, 512, 512, 128, 32, ratio, 3, selected)
    actual = kernels.build_attention_indices(*args, **kwargs)
    expected = packed_layout._build_attention_indices(*args, **kwargs)
    for a, b in zip(actual, expected):
        if a is None or b is None:
            assert a is b
        else:
            torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("ratio", [4, 128])
def test_projection_compaction_preserves_values_and_gradients(ratio):
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")
    layout = kernels.build_cp_compressor_layout(cu, 512, 512, 2, ratio)
    local = torch.randn(512, 1, 16, device="cuda", requires_grad=True)
    halo = torch.randn(layout.boundary_rows, 1, 16, device="cuda", requires_grad=True)
    gate = torch.randn_like(local, requires_grad=True)
    halo_gate = torch.randn_like(halo, requires_grad=True)
    actual = kernels.CompressorProjectionCompact.apply(local, gate, halo, halo_gate, layout)
    cap = layout.group_ids.numel()
    expected = tuple(
        packed_layout._compact_compressor_input(x, h, cu, 512, ratio, layout.boundary_rows, cap, 2)[
            0
        ]
        for x, h in ((local, halo), (gate, halo_gate))
    )
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    grads = tuple(torch.randn_like(value) for value in actual)
    inputs = (local, gate, halo, halo_gate)
    actual_grads = torch.autograd.grad(actual, inputs, grads, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, inputs, grads)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
