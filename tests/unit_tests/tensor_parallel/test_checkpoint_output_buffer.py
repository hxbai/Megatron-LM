# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fixed-address recompute outputs consumed by captured backward kernels."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from megatron.core.fusions import fused_mhc_kernels
from megatron.core.tensor_parallel import random as tp_random
from megatron.core.transformer import hyper_connection
from megatron.core.transformer.cuda_graphs import TECudaGraphHelper


@pytest.fixture
def cpu_recompute(monkeypatch):
    """Exercise real autograd/checkpoint lifetimes without a CUDA RNG tracker."""
    monkeypatch.setattr(tp_random, "_get_recompute_rng_states", lambda: (None, None))
    monkeypatch.setattr(tp_random, "_replay_rng_states", lambda *args: nullcontext())


def test_fixed_output_rebuild_restores_captured_bytes_and_gradients(cpu_recompute):
    assert hasattr(tp_random, "CheckpointOutputBuffer")
    backing = torch.full((20,), -1.0)
    consumer = backing[3:15].view(4, 3).requires_grad_()
    buffer = tp_random.CheckpointOutputBuffer(consumer)
    pointer = consumer.data_ptr()
    x = torch.linspace(-1.0, 1.0, 12).view(4, 3).requires_grad_()
    calls = []

    def producer(value):
        calls.append(torch.is_grad_enabled())
        output = buffer.writer
        output.copy_(value.square())
        return output

    class CapturedSquare(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            # A captured kernel reads its original address rather than a rebound TensorImpl.
            ctx.fixed_input = consumer
            return value.square()

        @staticmethod
        def backward(ctx, gradient):
            return 2 * ctx.fixed_input * gradient

    manager = tp_random.CheckpointWithoutOutputManager()
    checkpoint = tp_random.CheckpointWithoutOutput(
        fp8=None, ckpt_manager=manager, output_buffer=buffer
    )
    aggregate = checkpoint.checkpoint(producer, x)
    loss = CapturedSquare.apply(aggregate).sum()
    manager.discard_all_outputs_and_register_unified_recompute(loss)
    assert consumer.data_ptr() == pointer
    assert aggregate.data_ptr() == pointer
    assert consumer.untyped_storage().nbytes() == backing.untyped_storage().nbytes()
    with torch.no_grad():
        consumer.fill_(float("nan"))
    loss.backward()

    assert calls == [False, True]
    torch.testing.assert_close(consumer, x.detach().square())
    torch.testing.assert_close(x.grad, 4 * x.detach().pow(3))
    assert consumer.data_ptr() == pointer
    torch.testing.assert_close(backing[:3], torch.full((3,), -1.0))
    torch.testing.assert_close(backing[15:], torch.full((5,), -1.0))


def test_writer_preserves_offset_and_has_an_independent_version_counter():
    assert hasattr(tp_random, "CheckpointOutputBuffer")
    backing = torch.zeros(20)
    consumer = backing[3:15].view(4, 3).requires_grad_()
    buffer = tp_random.CheckpointOutputBuffer(consumer)
    original_version = consumer._version
    writer = buffer.writer
    assert not writer.requires_grad
    assert writer.data_ptr() == consumer.data_ptr()
    writer.add_(2)
    assert consumer._version == original_version
    assert buffer.writer is not writer
    torch.testing.assert_close(consumer, torch.full((4, 3), 2.0))
    torch.testing.assert_close(backing[:3], torch.zeros(3))


def test_fixed_output_rejects_a_producer_that_allocates(cpu_recompute):
    assert hasattr(tp_random, "CheckpointOutputBuffer")
    buffer = tp_random.CheckpointOutputBuffer(torch.empty(4, 3))
    checkpoint = tp_random.CheckpointWithoutOutput(fp8=None, output_buffer=buffer)
    with pytest.raises(RuntimeError, match="direct.write"):
        checkpoint.checkpoint(lambda x: x * 2, torch.ones(4, 3, requires_grad=True))


def test_fixed_output_rejects_rebound_consumer():
    assert hasattr(tp_random, "CheckpointOutputBuffer")
    consumer = torch.empty(4, 3)
    buffer = tp_random.CheckpointOutputBuffer(consumer)
    consumer.set_(torch.empty_like(consumer))
    with pytest.raises(RuntimeError, match="address"):
        _ = buffer.writer


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fused_entry", [False, True])
def test_aggregate_direct_write_matches_native_forward_and_gradients(dtype, fused_entry):
    assert hasattr(hyper_connection, "native_h_aggregate_into")
    assert hasattr(fused_mhc_kernels, "fused_h_aggregate_into")
    torch.manual_seed(42)
    x = torch.randn(3, 1, 4, 16, dtype=dtype, requires_grad=True)
    h = torch.randn(3, 1, 4, dtype=torch.float32, requires_grad=True)
    gradient = torch.randn(3, 1, 16, dtype=dtype)
    reference = hyper_connection.native_h_aggregate(x, h)
    reference.backward(gradient)

    direct_x = x.detach().clone().requires_grad_()
    direct_h = h.detach().clone().requires_grad_()
    storage = torch.empty(3 * 16 + 5, dtype=dtype)
    destination = storage[5:].view(3, 1, 16)
    if fused_entry:
        result = fused_mhc_kernels.fused_h_aggregate_into(
            direct_x, direct_h, destination, backend="native"
        )
    else:
        result = hyper_connection.native_h_aggregate_into(direct_x, direct_h, destination)
    assert result.data_ptr() == destination.data_ptr()
    result.backward(gradient)
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    torch.testing.assert_close(direct_x.grad, x.grad, rtol=0, atol=0)
    torch.testing.assert_close(direct_h.grad, h.grad, rtol=0, atol=0)


@pytest.mark.parametrize(
    "intervals,overlap", [({0: (0, 1), 1: (2, 3)}, False), ({0: (0, 2), 1: (1, 3)}, True)]
)
def test_static_graph_input_aliases_require_disjoint_lifetimes(intervals, overlap):
    assert hasattr(TECudaGraphHelper, "_validate_mhc_static_hidden_inputs")
    helper = SimpleNamespace(
        _uses_mhc_direct_write_inputs=lambda: True, _mhc_sample_order_intervals=intervals
    )
    tensor = torch.empty(4, 3)
    arguments = [(tensor,), (tensor,)]
    if overlap:
        with pytest.raises(RuntimeError, match="overlap"):
            TECudaGraphHelper._validate_mhc_static_hidden_inputs(helper, arguments)
    else:
        TECudaGraphHelper._validate_mhc_static_hidden_inputs(helper, arguments)
