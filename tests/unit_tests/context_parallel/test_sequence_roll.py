# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Compact token halos preserve the differentiable roll's real-document boundaries."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core import parallel_state
from megatron.core.context_parallel.sequence_roll import (
    prepare_contiguous_sequence_roll,
    roll_contiguous_fields,
)
from tests.unit_tests.test_utilities import Utils


@pytest.mark.parametrize("width", [1, 3])
def test_prefetched_token_halos_match_repeated_rolls(width):
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        group = parallel_state.get_context_parallel_group()
        device = torch.device("cuda", torch.cuda.current_device())
        _check_prefetched_halos(group, device, width)
    finally:
        Utils.destroy_model_parallel()


def _check_prefetched_halos(group, device, width):
    # The first document crosses rank 0's seam, followed by two padding rows.
    params = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 10, 14], dtype=torch.int32, device=device),
        cu_seqlens_q_padded=torch.tensor([0, 12, 16], dtype=torch.int32, device=device),
    )
    ids = torch.arange(group.rank() * 8, (group.rank() + 1) * 8, device=device).view(1, 8)
    padding = torch.zeros_like(ids, dtype=torch.bool)
    fields = (ids, None, padding)
    fill_values = (0, 0, True)
    context = prepare_contiguous_sequence_roll(fields, group, params, width, fill_values)
    assert context is not None
    assert context.halos[0].numel() == width
    assert context.halos[2].dtype == torch.bool
    expected = fields
    for depth in range(width):
        fields = context.roll(fields, depth)
        expected = roll_contiguous_fields(expected, group, params, fill_values)
        for result, reference in zip(fields, expected):
            if reference is not None:
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
    assert prepare_contiguous_sequence_roll(fields, group, params, 9, fill_values) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for graph capture.")
def test_prepare_contiguous_sequence_roll_capturable_in_cuda_graph():
    """prepare_contiguous_sequence_roll must avoid unpinned H2D copies and scalar syncs."""
    Utils.initialize_model_parallel(context_parallel_size=2)
    try:
        group = parallel_state.get_context_parallel_group()
        device = torch.device("cuda", torch.cuda.current_device())
        params = SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, 10, 14], dtype=torch.int32, device=device),
            cu_seqlens_q_padded=torch.tensor([0, 12, 16], dtype=torch.int32, device=device),
        )
        ids = torch.arange(group.rank() * 8, (group.rank() + 1) * 8, device=device).view(1, 8)
        padding = torch.zeros_like(ids, dtype=torch.bool)
        fields = (ids, None, padding)
        fill_values = (0, 0, True)

        # Warmup eager once on capture stream to initialize NCCL P2P channels.
        capture_stream = torch.cuda.Stream()
        with torch.cuda.stream(capture_stream):
            expected_ctx = prepare_contiguous_sequence_roll(fields, group, params, 2, fill_values)
            expected_rolled = expected_ctx.roll(fields, 0)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured_ctx = prepare_contiguous_sequence_roll(fields, group, params, 2, fill_values)
            captured_rolled = captured_ctx.roll(fields, 0)
        graph.replay()
        torch.cuda.synchronize()

        for actual, expected in zip(captured_rolled, expected_rolled):
            if expected is not None:
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        Utils.destroy_model_parallel()

