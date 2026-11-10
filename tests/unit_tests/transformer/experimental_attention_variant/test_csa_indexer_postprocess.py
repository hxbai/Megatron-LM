# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""THD indexer glue preserves causal validity and sparse-loss probabilities."""

import pytest
import torch

from megatron.core.ops.attention.csa import thd_indexer_kernels
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    csa_indexer_loss_kernels,
)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_thd_causal_lengths_and_sanitization(device):
    cu_q = torch.tensor([0, 3, 3, 6], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 2, 2, 3], dtype=torch.int32, device=device)
    offsets = torch.tensor([2, 0, 0], dtype=torch.int32, device=device)
    lengths = thd_indexer_kernels.build_seq_lens(cu_q, cu_k, 8, 2, offsets)
    expected_lengths = torch.tensor([1, 2, 2, 0, 1, 1, 0, 0], dtype=torch.int32, device=device)
    assert torch.equal(lengths, expected_lengths)
    candidates = torch.tensor([[0, 1, 7]] * 8, dtype=torch.int32, device=device)
    scores = torch.zeros(8, 3, device=device)
    scores[2, 1] = float("nan")
    ids, counts = thd_indexer_kernels.sanitize_topk(candidates, scores, lengths, output_width=5)
    expected = torch.full((8, 5), -1, dtype=torch.int32, device=device)
    expected[[0, 1, 2, 4, 5], 0] = 0
    expected[1, 1] = 1
    assert torch.equal(ids, expected)
    assert torch.equal(
        counts, torch.tensor([1, 2, 1, 0, 1, 1, 0, 0], dtype=torch.int32, device=device)
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
        ),
    ],
)
def test_sparse_loss_postprocess_preserves_probabilities_and_invalidates_padding(device):
    scores = torch.tensor([[0.0, 1.0, 2.0], [3.0, 2.0, 1.0]], device=device)
    ids = torch.tensor([[2, 0, -1], [1, 2, -1]], dtype=torch.int32, device=device)
    physical = torch.tensor([[9, 7, -1], [4, 5, -1]], dtype=torch.int32, device=device)
    padding = torch.tensor([False, True], device=device)
    predict, logical, mapped = csa_indexer_loss_kernels.prepare_sparse_loss(
        scores, ids, padding, physical
    )
    expected = torch.tensor([[0.0, 0.0, 0.0], [1 / 3, 1 / 3, 1 / 3]], device=device)
    expected[0, :2] = torch.softmax(torch.tensor([2.0, 0.0], device=device), dim=-1)
    torch.testing.assert_close(predict, expected)
    assert torch.equal(logical[0], ids[0]) and torch.all(logical[1] == -1)
    assert torch.equal(mapped[0], physical[0]) and torch.all(mapped[1] == -1)
