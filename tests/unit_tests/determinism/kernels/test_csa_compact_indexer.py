# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Replay compact Top-K, packed metadata, and MXFP8 quantization."""

import pytest
import torch

from megatron.core.ops.attention.csa import thd_indexer_kernels
from megatron.core.quantization import indexer_quantization
from megatron.core.transformer.experimental_attention_variant.csa_utils import (
    fused_sparse_attention,
)
from tests.unit_tests.determinism.kernels.harness import assert_replays_bit_exact, seeded

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("packed", [False, True])
def test_indexer_mxfp8_quantization_replays(packed):
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("MXFP8 requires SM100+")
    if not indexer_quantization.HAVE_TE_MXFP8 or not indexer_quantization.HAVE_TRITON:
        pytest.skip("requires Transformer Engine MXFP8 and Triton")
    seeded()
    shape = (256, 64, 128) if packed else (2, 128, 64, 128)
    value = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    kwargs = {}
    if packed:
        cu = torch.tensor([0, 127, 256], device="cuda", dtype=torch.int32)
        kwargs = dict(
            cu_seqlens=cu,
            cu_seqlens_scale_padded=indexer_quantization.make_indexer_mxfp8_scale_cu_seqlens(
                cu, 64
            ),
        )

    def run(x):
        quantized, scale = indexer_quantization.quantize_indexer_mxfp8(x, **kwargs)
        # Byte views also cover E8M0 padding and NaN payloads.
        return quantized.view(torch.uint8), scale.view(torch.uint8)

    assert_replays_bit_exact(run, (value,), backward=False, contention=True)


def test_compact_bf16_topk_replays():
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("compact Top-K requires SM100+")
    pytest.importorskip("cudnn")
    seeded()
    q = torch.randn(256, 1, 64, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(64, 1, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(256, 1, 64, device="cuda", dtype=torch.bfloat16)
    if not fused_sparse_attention.bshd_compact_indexer_available(q, k):
        pytest.skip("requires cuDNN compact Top-K wrapper")

    def run(query, key, w):
        return fused_sparse_attention.indexer_topk(
            query, key, w, 32, ratio=4, deterministic=True, return_softmax=True
        )

    assert_replays_bit_exact(run, (q, k, weights), backward=False, contention=True)


def test_compact_metadata_replays():
    cu_q = torch.tensor([0, 65, 128, 256], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 16, 31, 63], device="cuda", dtype=torch.int32)
    value = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, 5, 9], device="cuda", dtype=torch.int32)

    def run(x):
        compact_cu, rows = fused_sparse_attention.build_thd_compact_k_layout(cu_q, cu_k, 64, 4)
        packed = fused_sparse_attention.pack_thd_compact_k(x, rows)
        candidates = torch.empty(4, device="cuda", dtype=torch.int64)
        fused_sparse_attention._refresh_thd_compact_cand_batch_offsets(candidates, cu_q, 4, offsets)
        scale_cu = torch.empty_like(cu_q)
        indexer_quantization.refresh_indexer_mxfp8_scale_cu_seqlens(scale_cu, cu_q, 64)
        return compact_cu, rows, packed, candidates, scale_cu

    assert_replays_bit_exact(run, (value,), backward=False, contention=True)


def test_thd_indexer_metadata_and_selection_replay():
    seeded()
    cu_q = torch.tensor([0, 65, 65, 256], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 16, 16, 63], device="cuda", dtype=torch.int32)
    offsets = torch.tensor([7, 0, 3], device="cuda", dtype=torch.int32)
    scores = torch.randn(256, 64, device="cuda")
    ids = torch.randint(-1, 70, (256, 32), device="cuda", dtype=torch.int32)

    def run(score, selected):
        lengths = thd_indexer_kernels.build_seq_lens(cu_q, cu_k, 256, 4, offsets)
        return thd_indexer_kernels.sanitize_topk(selected, score, lengths, 128)

    assert_replays_bit_exact(run, (scores, ids), backward=False, contention=True)
