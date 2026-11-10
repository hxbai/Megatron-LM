# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compact CP indexer layout contract."""

import torch

from megatron.core.transformer.experimental_attention_variant.csa_utils import cp_utils


def test_cp_compact_indexer_returns_logical_ids_with_physical_padding(monkeypatch):
    cu_q = torch.tensor([0, 7, 12], dtype=torch.int32)
    cu_k = torch.tensor([0, 1, 2], dtype=torch.int32)
    q = torch.zeros(8, 2, 4, dtype=torch.bfloat16)
    k = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    weights = torch.ones(8, 2, dtype=torch.bfloat16)
    seen = {}
    prediction = torch.ones(8, 2)

    def topk(query, key, _weights, **kwargs):
        seen.update(kwargs)
        seen["key"] = key
        selected = torch.zeros(query.shape[0], 2, dtype=torch.int32)
        return selected, torch.ones(query.shape[0], dtype=torch.int32), prediction

    monkeypatch.setattr(cp_utils, "indexer_topk", topk)
    # Exercise the public eager API without invoking compiler tooling in this CPU test.
    monkeypatch.setattr(
        cp_utils, "build_cp_indexer_layout", cp_utils.build_cp_indexer_layout.__wrapped__
    )
    monkeypatch.setattr(cp_utils, "pack_thd_compact_k", cp_utils.pack_thd_compact_k.__wrapped__)
    result, logical, actual_prediction = cp_utils.compute_cp_indexer_topk(
        q,
        weights,
        k,
        cu_q,
        cu_k,
        global_start=4,
        ratio=4,
        topk_width=2,
        indexer_softmax_scale=0.5,
        max_seqlen_q=7,
        return_softmax=True,
    )
    assert result.shape == (8, 2)
    assert actual_prediction is prediction
    assert torch.equal(logical[1], torch.tensor([0, 1, 2, 4], dtype=torch.int32))
    assert seen["key"].shape == (6, 4)
    assert torch.equal(seen["key"][[0, 3]], k[:2])
    assert torch.count_nonzero(seen["key"][[1, 2, 4, 5]]) == 0
    assert seen["cu_seqlens_kv"][-1] == seen["key"].shape[0]
    assert torch.equal(seen["q_causal_offsets"], torch.tensor([4, 0, 0], dtype=torch.int32))
