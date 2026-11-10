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
