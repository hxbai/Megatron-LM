# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Host regressions for GTP ownership and accumulation boundaries."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel import random as tp_random


@pytest.mark.parametrize(
    ("graphed", "full_iteration"),
    [(False, False), (True, False), (True, True)],
)
def test_released_rs_ticket_does_not_overwrite_pending_result(monkeypatch, graphed, full_iteration):
    cache = gtp.GTPWeightCache()
    alloc_count = 0

    def _alloc(*args, **kwargs):
        nonlocal alloc_count
        alloc_count += 1
        return torch.empty(2)

    monkeypatch.setattr(gtp, "_FULL_ITERATION", full_iteration)
    monkeypatch.setattr(cache, "_allocate_buffer", _alloc)
    param = SimpleNamespace(
        chain_id=(gtp.GTPChain.GRAPHED if graphed else gtp.GTPChain.UNGRAPHED).value,
        _get_cache_key=lambda *args, **kwargs: ("rs",),
    )
    first = cache.reserve(param, torch.float32, fwd=False, reduce_scatter=True)
    second = cache.reserve(param, torch.float32, fwd=False, reduce_scatter=True)
    first_buffer = cache.get(first)
    first_buffer.fill_(1)
    cache.release(first)
    if graphed and not full_iteration:
        assert cache.get(first) is first_buffer
    pending = cache.get(second)
    if not graphed or full_iteration:
        # Eager and full-iteration graphs recycle released RS buffers across tickets.
        assert pending is first_buffer
        assert alloc_count == 1
    else:
        assert pending is not first_buffer
        assert alloc_count == 2
    pending.fill_(7)
    cache.get(first).fill_(11)
    torch.testing.assert_close(pending, torch.full((2,), 7.0))


def test_native_fp8_detach_preserves_owner_without_copying_runtime_state():
    class Storage:
        def __init__(self, values):
            self.values = values

        def detach(self):
            return Storage(self.values)

    cls = gtp._gtp_native_fp8_subclass(Storage)
    weight = cls(torch.ones(2))
    weight.next_w = object()
    weight.all_gather_and_prefetch = lambda **kwargs: weight.next_w
    weight.all_gather_and_prefetch_bwd = lambda **kwargs: weight.next_w
    weight.wgrad_reduce_scatter = lambda *args, **kwargs: weight.next_w
    weight.get_wgrad_tensor = lambda: weight.next_w
    saved = weight.detach().detach()
    weight.next_w = object()
    assert saved.values is weight.values
    assert getattr(saved, "_gtp_saved_weight_owner", None) is weight
    assert saved.materialize_group_for_forward() is weight.next_w
    assert saved.materialize_group_for_backward() is weight.next_w
    assert saved.finalize_group_grads(None) is weight.next_w
    assert saved.grad_buffer() is weight.next_w


def test_native_checkpoint_marks_only_recomputed_forward(monkeypatch):
    monkeypatch.setattr(tp_random, "_get_all_rng_states", lambda: ())
    monkeypatch.setattr(tp_random, "_set_all_rng_states", lambda *args: None)
    monkeypatch.setattr(tp_random, "_fork_rng", nullcontext)
    monkeypatch.setattr(gtp, "in_fp8_activation_recompute_phase", lambda: False)
    phases = []

    def function(value):
        phases.append(gtp.in_activation_recompute_phase())
        return value.square()

    value = torch.tensor([2.0, 3.0], requires_grad=True)
    result = tp_random.CheckpointFunction.apply(function, False, value)
    result.sum().backward()
    assert phases == [False, True]
    assert not gtp.in_activation_recompute_phase()
    torch.testing.assert_close(value.grad, 2 * value.detach())


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_native_gradient_promoted_before_rs_scaling(dtype, monkeypatch):
    weight = SimpleNamespace(main_grad=torch.zeros(2, dtype=torch.float32))
    param = SimpleNamespace(
        _weights=[weight],
        _debug_name="embedding",
        group=SimpleNamespace(size=lambda: 3),
        _prepare_wgrad_reduce_scatter_inputs=lambda gradients: (gradients, gradients),
    )
    param._prescale_wgrads_for_mean_rs = lambda gradients: (
        gtp.GTPShardedParam._prescale_wgrads_for_mean_rs(param, gradients)
    )
    monkeypatch.setattr(gtp.GTP_CONFIG, "check_param_states", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
    monkeypatch.setattr(
        gtp,
        "_wgrad_pool_get",
        lambda shape, dtype, device: torch.empty(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(gtp, "nvtx_range_push", lambda *args: None)
    monkeypatch.setattr(gtp, "nvtx_range_pop", lambda *args: None)
    monkeypatch.setattr(
        gtp, "reduce_scatter_along_first_dim", lambda value, *args, **kwargs: (value, None)
    )
    gradient = torch.tensor([1.0, 0.03125], dtype=dtype)
    expected = gradient.float() / 3
    output, _, _ = gtp.GTPShardedParam._reduce_scatter(param, [gradient], async_op=False)
    assert output[0].dtype == torch.float32
    torch.testing.assert_close(output[0], expected, rtol=0, atol=0)


def _window():
    assert hasattr(gtp, "WgradAccumulationWindow"), "GTP must count this window's forwards"
    return gtp.WgradAccumulationWindow()


def test_accumulation_uses_current_forward_count_across_changing_windows():
    window = _window()
    for count in (2, 4, 1, 3):
        for _ in range(count - 1):
            window.record_forward(grad_enabled=True)
            window.record_backward()
            assert not window.ready_to_reduce
        window.record_forward(grad_enabled=True)
        window.finish_forward()
        assert not window.ready_to_reduce
        window.record_backward()
        assert window.ready_to_reduce
        window.reset()


@pytest.mark.parametrize("ambiguous", ["checkpoint", "late_forward", "backward_without_forward"])
def test_ambiguous_accumulation_defers_to_fence(ambiguous):
    window = _window()
    window.record_forward(grad_enabled=True)
    if ambiguous == "checkpoint":
        window.record_forward(grad_enabled=False)
    elif ambiguous == "late_forward":
        window.finish_forward()
        window.record_forward(grad_enabled=True)
    else:
        window.record_backward()
        window.record_backward()
    window.finish_forward()
    window.record_backward()
    assert not window.ready_to_reduce
    window.reset()
    window.record_forward(grad_enabled=True)
    window.finish_forward()
    window.record_backward()
    assert window.ready_to_reduce


def test_completed_accumulation_rejects_additional_uses():
    window = _window()
    window.record_forward(grad_enabled=True)
    window.finish_forward()
    window.record_backward()
    with pytest.raises(RuntimeError):
        window.record_forward(grad_enabled=True)
    with pytest.raises(RuntimeError):
        window.record_backward()


@pytest.mark.parametrize("raise_during_rebuild", [False, True])
def test_selective_recompute_restores_native_phase(raise_during_rebuild, monkeypatch):
    monkeypatch.setattr(tp_random, "_replay_rng_states", lambda *args: nullcontext())
    monkeypatch.setattr(gtp, "in_fp8_activation_recompute_phase", lambda: False)
    value = torch.tensor(3.0, requires_grad=True)

    def rebuild(value):
        assert gtp.in_activation_recompute_phase()
        if raise_during_rebuild:
            raise ValueError("rebuild failed")
        return value.square()

    region = SimpleNamespace(
        state=tp_random._RegionState.RECORDED,
        _unstash_inputs=lambda: (value,),
        _output_buffer=None,
        _rng_states=None,
        _rng_contents=None,
        _te_context=SimpleNamespace(second_pass=nullcontext),
        _function=rebuild,
        _layout=SimpleNamespace(rebuild=lambda values: values),
        _share_rebuilt_storages=lambda outputs: None,
    )
    if raise_during_rebuild:
        with pytest.raises(ValueError, match="rebuild failed"):
            tp_random._RecomputeRegion.rebuild(region)
    else:
        tp_random._RecomputeRegion.rebuild(region)
        region._rebuilt[0][0].backward()
        torch.testing.assert_close(value.grad, torch.tensor(6.0))
    assert not gtp.in_activation_recompute_phase()
