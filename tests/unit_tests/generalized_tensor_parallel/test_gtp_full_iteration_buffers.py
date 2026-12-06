# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import pytest
import torch

from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_api import HAVE_GTP
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _make_gtp_linear,
    reset_gtp_globals,
)
from tests.unit_tests.test_utilities import Utils


def test_capture_does_not_borrow_eager_wgrad_storage(monkeypatch):
    """A graph must not keep a scratch address that eager work can later overwrite."""
    Utils.initialize_distributed()
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    eager = gtp._wgrad_pool_get((1024,), torch.float32, "cuda")
    assert eager._from_gtp_wgrad_pool
    gtp._wgrad_pool_put(eager)
    result = torch.empty_like(eager)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        scratch = gtp._wgrad_pool_get(eager.shape, eager.dtype, eager.device)
        scratch.fill_(3)
        result.copy_(scratch)
        # Graph-owned scratch is never cached for eager reuse, whatever release path sees it.
        assert not scratch._from_gtp_wgrad_pool
        gtp._wgrad_pool_put(scratch)
    assert scratch.data_ptr() != eager.data_ptr()
    assert gtp._wgrad_pool_get(eager.shape, eager.dtype, eager.device) is eager
    assert not gtp._wgrad_buf_pool.get((eager.shape, eager.dtype))
    for _ in range(3):
        eager.fill_(9)
        graph.replay()
        torch.testing.assert_close(result, torch.full_like(result, 3))


@pytest.mark.skipif(not HAVE_GTP, reason="GTP requires TransformerEngine >= 2.19")
def test_full_iteration_fp32_accumulation_scratch_lifetime(monkeypatch):
    """Captured send scratch must outlive its RS-stream reader under allocation pressure.

    The RS stream still reads the compute-stream send buffer after _wait_reduce_scatter
    releases it; without last-reader tracking the graph pool hands that storage to the next
    compute-stream allocation. (The all-to-all scratch is allocated on the RS stream itself,
    so compute-stream pressure cannot alias it.)
    """
    Utils.initialize_distributed()
    group = torch.distributed.group.WORLD
    world_size = group.size()
    if world_size <= 2:
        pytest.skip("FP32-accumulation reduce-scatter requires more than two ranks")
    assert not gtp.is_gtp_symm_pool_registered(group)
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})
    layer = _make_gtp_linear(128, 32 * world_size, group)
    gtp.classify_gtp_chains(layer)
    weight = layer.weight
    weight.main_grad = torch.zeros_like(weight)
    source = torch.empty(weight._unsharded_shape, dtype=torch.bfloat16, device="cuda")
    source.fill_(group.rank())
    calls = []

    def forward_backward_func(**_):
        weight.main_grad.zero_()
        buffer = weight.get_wgrad_tensor()
        buffer.copy_(source)
        weight.wgrad_reduce_scatter(buffer, async_op=True)
        del buffer
        # This list is populated only by the non-registered all-to-all/FP32-sum path.
        assert len(weight._rs_a2a_bufs) == 1
        calls.append(torch.cuda.is_current_stream_capturing())
        rs_stream = gtp.get_rs_stream(weight.chain_id, group)
        with torch.cuda.stream(rs_stream):
            torch.cuda._sleep(5_000_000)
        weight._wait_reduce_scatter(finalize_grad=True)
        assert weight._rs_a2a_bufs is None and weight._wgrad_input_bufs is None
        # Do not join the RS stream until after these overwrites. Incorrectly freed send
        # scratch can be recycled while the reduce-scatter is still reading it.
        pressure = [torch.empty_like(source) for _ in range(8)]
        for allocation in pressure:
            allocation.fill_(-100)
        torch.cuda.current_stream().wait_stream(rs_stream)
        return [{"loss": weight.main_grad}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[torch.nn.Identity()],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )
    try:
        wrapper(**kwargs)
        wrapper(**kwargs)
        for step in range(10):
            source.fill_(group.rank() + step)
            result = wrapper(**kwargs)
            torch.cuda.synchronize()
            expected = step + (world_size - 1) / 2
            torch.testing.assert_close(
                result[0]["loss"], torch.full_like(weight.main_grad, expected), atol=0, rtol=0
            )
        assert calls == [False, True], "Replay must not repeat Python scratch allocation"
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()


@pytest.mark.skipif(not HAVE_GTP, reason="GTP requires TransformerEngine >= 2.19")
def test_full_iteration_reuses_rs_output_buffers_across_layers(monkeypatch):
    """Full-iteration CUDA graphs recycle released RS output buffers across layers.

    Unlike per-layer local CUDA graphs, a full-iteration graph captures the entire backward
    cascade as one graph with internal stream events. Reusing pooled RS output buffers keeps
    cache size bounded by in-flight depth (<= 2) instead of layer count, with zero allocations
    during capture and exact gradients on replay.
    """
    Utils.initialize_distributed()
    group = torch.distributed.group.WORLD
    world_size = group.size()
    if world_size < 2:
        pytest.skip("GTP reduce-scatter requires at least two ranks")

    num_layers = 6
    cache = gtp.GTPWeightCache()
    orig_allocate = cache._allocate_buffer
    rs_allocs_total = 0
    rs_allocs_during_capture = 0

    def counting_allocate(param, dtype, reduce_scatter=False, fwd=True):
        nonlocal rs_allocs_total, rs_allocs_during_capture
        if reduce_scatter:
            rs_allocs_total += 1
            if torch.cuda.is_current_stream_capturing():
                rs_allocs_during_capture += 1
        return orig_allocate(param, dtype, reduce_scatter=reduce_scatter, fwd=fwd)

    monkeypatch.setattr(cache, "_allocate_buffer", counting_allocate)
    monkeypatch.setattr(gtp, "_GTP_CACHE", cache)
    monkeypatch.setattr(gtp, "_wgrad_buf_pool", {})
    monkeypatch.setattr(gtp, "_FULL_ITERATION", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(gtp.GTP_CONFIG, "reduce_scatter_with_fp32_accumulation", False)
    monkeypatch.setattr(gtp.GTP_CONFIG, "calculate_per_token_loss", False)
    monkeypatch.setattr("megatron.core.full_cuda_graph.get_all_rng_states", lambda: {})

    layers = torch.nn.ModuleList(
        [_make_gtp_linear(128, 32 * world_size, group) for _ in range(num_layers)]
    )
    gtp.classify_gtp_chains(layers)
    weights = [layer.weight for layer in layers]
    # Wire forward chain (0 -> 1 -> ... -> N-1) so reverse backward cascades drain next_w.
    for idx in range(num_layers):
        weights[idx].prev_w = weights[idx - 1] if idx > 0 else None
        weights[idx].next_w = weights[idx + 1] if idx + 1 < num_layers else None
        weights[idx].main_grad = torch.zeros(
            weights[idx].shape, dtype=torch.float32, device="cuda"
        )

    sources = [
        torch.empty(weights[idx]._unsharded_shape, dtype=torch.float32, device="cuda")
        for idx in range(num_layers)
    ]

    def forward_backward_func(**_):
        for weight in weights:
            weight.main_grad.zero_()
        # Backward walks layers in reverse order; each layer launches async RS then drains next_w.
        for idx in range(num_layers - 1, -1, -1):
            weight = weights[idx]
            buf = weight.get_wgrad_tensor()
            buf.copy_(sources[idx])
            weight.wgrad_reduce_scatter(buf, async_op=True)
            del buf
        # Drain the last in-flight RS (layer 0) inside the captured graph.
        weights[0]._wait_reduce_scatter(finalize_grad=True)
        weights[0]._already_finalized = False
        gtp.wait_for_gtp_grad_reduction_on_current_stream()
        return [{"grads": [w.main_grad for w in weights]}]

    wrapper = FullCudaGraphWrapper(forward_backward_func, cuda_graph_warmup_steps=1)
    wrapper.reset_cuda_graph()
    kwargs = dict(
        model=[layers],
        data_iterator=None,
        num_microbatches=1,
        seq_length=1,
        forward_only=False,
    )
    try:
        # Warmup (iter 0) + capture (iter 1)
        for init_step in range(2):
            for idx in range(num_layers):
                sources[idx].fill_(float(group.rank() + 10 * idx + init_step))
            wrapper(**kwargs)
            torch.cuda.synchronize()

        # Pool size must stay bounded by cascade depth (2), not grow to num_layers (6).
        assert rs_allocs_total <= 2, f"Expected <= 2 pooled RS buffers, got {rs_allocs_total}"
        assert rs_allocs_during_capture == 0, (
            f"Expected zero RS allocations during graph capture, got {rs_allocs_during_capture}"
        )

        # Replay across changing inputs to verify every layer gets its exact distinct gradient.
        for step in range(5):
            for idx in range(num_layers):
                sources[idx].fill_(float(group.rank() + 100 * (idx + 1) + step))
            result = wrapper(**kwargs)
            torch.cuda.synchronize()
            grads = result[0]["grads"]
            for idx in range(num_layers):
                expected = (world_size - 1) / 2.0 + 100.0 * (idx + 1) + float(step)
                torch.testing.assert_close(
                    grads[idx],
                    torch.full_like(grads[idx], expected),
                    atol=1e-5,
                    rtol=1e-5,
                )
    finally:
        torch.cuda.synchronize()
        wrapper.reset_cuda_graph()
