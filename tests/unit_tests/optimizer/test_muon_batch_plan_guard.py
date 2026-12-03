# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fail before batched weight communication when peers disagree about its plan."""

import pytest
import torch

from megatron.core.optimizer import emerging_optimizers as eo


def _optimizer_and_batch(monkeypatch, *, matching):
    optimizer = object.__new__(eo.TensorParallelMuon)
    optimizer._verified_gtp_batch_plans = set()
    param = torch.nn.Parameter(torch.ones(2, 3))
    group = {"params": [param]}
    key = optimizer._GtpBatchKey(object(), 2, 3, 0, param.dtype)
    batches = [(key, [(param, group)])]
    exchanges = []

    def gather(output, local, process_group):
        exchanges.append(process_group)
        output.fill_(local.item())
        if not matching[0]:
            output[1] = local.item() ^ 1

    monkeypatch.setattr(eo, "get_pg_size", lambda process_group: 2)
    optimizer._all_gather_plan_hash = gather
    return optimizer, batches, exchanges


def test_first_plan_mismatch_raises_before_weight_communication(monkeypatch):
    optimizer, batches, _ = _optimizer_and_batch(monkeypatch, matching=[False])
    key, items = batches[0]
    param, group = items[0]
    param.grad = torch.ones_like(param)
    optimizer.param_groups = [group]
    optimizer.ns_batch_size = 2
    optimizer.ns_batch_max_bytes = 1024
    optimizer._init_group = lambda group: None
    optimizer._gtp_batch_key = lambda param: key

    def apply_weight_update(batches):
        param.add_(1)

    optimizer._step_gtp_batches = apply_weight_update
    with pytest.raises(RuntimeError, match="same batches"):
        optimizer.step()
    torch.testing.assert_close(param, torch.ones_like(param), rtol=0, atol=0)


def test_verified_plan_is_cached_without_another_collective(monkeypatch):
    optimizer, batches, exchanges = _optimizer_and_batch(monkeypatch, matching=[True])
    optimizer._exchange_gtp_batch_plans(batches)
    optimizer._exchange_gtp_batch_plans(batches)
    assert len(exchanges) == 1


def test_rejected_plan_is_not_cached(monkeypatch):
    matching = [False]
    optimizer, batches, exchanges = _optimizer_and_batch(monkeypatch, matching=matching)
    with pytest.raises(RuntimeError, match="same batches"):
        optimizer._exchange_gtp_batch_plans(batches)
    matching[0] = True
    optimizer._exchange_gtp_batch_plans(batches)
    optimizer._exchange_gtp_batch_plans(batches)
    assert len(exchanges) == 2
