# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay the deterministic parts of the optional CSA compressor backends."""

import pytest
import torch

from megatron.core.ops.attention.csa import fused_compressor as fused
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded


def test_frontend_pooling_and_input_gradients_replay():
    if not fused.fused_compressor_available():
        pytest.skip("requires supported GPU and cudnn-frontend CSA compressor")
    seeded()
    kv = torch.randn(128, 1, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn_like(kv, requires_grad=True)
    # dAPE uses atomic accumulation; replay checks only deterministic components.
    ape = torch.randn(4, 256, device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 64, 128], device="cuda", dtype=torch.int32)
    cuc = torch.tensor([0, 16, 32], device="cuda", dtype=torch.int32)

    def run(values, scores):
        return fused.maybe_compress_thd_fused(
            values, scores, ape, cu, cuc, 32, ratio=4, head_dim=128, coff=2
        )

    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        assert_replays_bit_exact(run, (kv, gate), contention=True)
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_fused_compaction_replays():
    from megatron.core.ops.attention.csa import thd_layout_kernels as kernels

    if not torch.cuda.is_available() or not kernels._CUTE_AVAILABLE:
        pytest.skip("requires CUDA and CuTeDSL")
    seeded()
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")
    x = torch.randn(512, 1, 16, device="cuda", requires_grad=True)
    halo = torch.randn(128, 1, 16, device="cuda", requires_grad=True)

    def run(local, boundary):
        return kernels.CompressorInputCompact.apply(local, boundary, cu, 512, 4, 8, 136, 2)

    assert_replays_bit_exact(run, (x, halo), contention=True)


def test_contiguous_rope_position_mapping_replays():
    from megatron.core.fusions.fused_mla_yarn_rope_apply import fused_mla_rope_out_of_place

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    seeded()
    cu = torch.tensor([0, 17, 17, 101, 155], device="cuda", dtype=torch.int32)
    x = torch.randn(96, 2, 128, device="cuda", requires_grad=True)
    phase = torch.randn(156, 64, device="cuda")
    cos, sin = phase.cos(), phase.sin()

    def run(value):
        return fused_mla_rope_out_of_place(
            value, cos, sin, 64, 64, cu_seqlens_q=cu, thd_global_start=80, remove_interleaving=True
        )

    assert_replays_bit_exact(run, (x,), contention=True)


def test_final_index_lowering_replays():
    from megatron.core.ops.attention.csa import thd_layout_kernels as kernels

    if not torch.cuda.is_available() or not kernels._CUTE_AVAILABLE:
        pytest.skip("requires CUDA and CuTeDSL")
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")

    def run(prefixes):
        return kernels.build_attention_indices(
            prefixes, 512, 512, 128, 32, 0, 0, compressed_rows=0, output_alignment=128
        )

    assert_replays_bit_exact(run, (cu,), backward=False, contention=True)


def test_projection_compaction_replays():
    from megatron.core.ops.attention.csa import thd_layout_kernels as kernels

    if not torch.cuda.is_available() or not kernels._CUTE_AVAILABLE:
        pytest.skip("requires CUDA and CuTeDSL")
    seeded()
    cu = torch.tensor([0, 37, 37, 700, 1024], dtype=torch.int32, device="cuda")
    layout = kernels.build_cp_compressor_layout(cu, 512, 512, 2, 4)
    x = torch.randn(512, 1, 16, device="cuda", requires_grad=True)
    gate = torch.randn_like(x, requires_grad=True)
    halo = torch.randn(layout.boundary_rows, 1, 16, device="cuda", requires_grad=True)
    halo_gate = torch.randn_like(halo, requires_grad=True)

    def run(local, scores, boundary, boundary_scores):
        return kernels.CompressorProjectionCompact.apply(
            local, scores, boundary, boundary_scores, layout
        )

    assert_replays_bit_exact(run, (x, gate, halo, halo_gate), contention=True)


# CC 10.7 uses the sm_100f runtime compilation target for the same replay cases.
