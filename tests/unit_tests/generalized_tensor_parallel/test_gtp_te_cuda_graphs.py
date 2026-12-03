# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Host lifecycle regressions for GTP inside TE's per-callable graph boundaries."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import gtp_cuda_graphs, gtp_te_cuda_graphs


class _Stream:
    def __init__(self):
        self.unjoined = False

    def wait_stream(self, stream):
        stream.unjoined = False

    def wait_event(self, event):
        event.waits += 1


class _Event:
    def __init__(self, **kwargs):
        self.records = 0
        self.waits = 0

    def record(self, *args):
        self.records += 1


@pytest.fixture
def communication(monkeypatch):
    """Model only the unavailable CUDA/collective boundary; use real autograd and tracking."""
    caller, ag, rs = _Stream(), _Stream(), _Stream()
    capturing = SimpleNamespace(value=True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing.value)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(gtp_te_cuda_graphs, "is_graphed_chain", lambda name: name == "graphed")

    def drain(*, params, skip_rs=False, finalize_after_drain=False, graphed_only=False):
        assert graphed_only
        for param in params:
            param._prefetch_handle = None
            if not skip_rs and getattr(param, "pending_grad", None) is not None:
                assert finalize_after_drain
                param.main_grad.add_(param.pending_grad)
                param.pending_grad = None

    monkeypatch.setattr(gtp_te_cuda_graphs, "wait_async_comms", drain)
    return SimpleNamespace(caller=caller, ag=ag, rs=rs, capturing=capturing)


class _WeightOp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, communication):
        ctx.weight = weight
        ctx.communication = communication
        return value * weight

    @staticmethod
    def backward(ctx, grad):
        weight, communication = ctx.weight, ctx.communication
        communication.rs.unjoined = True
        gtp_cuda_graphs.register_capture_comm(weight, communication.rs, reduce_scatter=True)
        # Two finalizations of one shared weight must remain two readiness notifications.
        gtp_cuda_graphs.register_capture_wgrad_finalize(weight)
        gtp_cuda_graphs.register_capture_wgrad_finalize(weight)
        weight.pending_grad = grad.sum().reshape_as(weight)
        return grad * weight, None, None


class _Layer(torch.nn.Module):
    def __init__(self, communication):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.weight.is_gtp_weight_remat = True
        self.weight.chain_id = "graphed"
        self.weight.main_grad = torch.zeros(())
        self.weight._prefetch_handle = None
        self.weight._recompute_prefetch_handle = None
        self.communication = communication
        self.prefetched = torch.nn.Parameter(torch.tensor(9.0))

    def forward(self, value):
        self.communication.ag.unjoined = True
        self.weight._prefetch_handle = object()
        gtp_cuda_graphs.register_capture_comm(
            self.weight, self.communication.ag, reduce_scatter=False
        )
        # Prefetch reads may belong to the next graph's module.
        gtp_cuda_graphs.register_capture_params_to_ensure_ready((self.prefetched,))
        output = _WeightOp.apply(value, self.weight, self.communication)
        return output, output * 2


def test_capture_joins_owned_streams_and_finalizes_backward(communication):
    layer = _Layer(communication)
    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(layer)
    value = torch.ones(3, requires_grad=True)

    outputs = wrapped(value)
    assert not communication.ag.unjoined
    assert layer.weight._prefetch_handle is None
    sum(output.sum() for output in outputs).backward()

    assert not communication.rs.unjoined
    torch.testing.assert_close(value.grad, torch.full((3,), 6.0))
    torch.testing.assert_close(layer.weight.main_grad, torch.tensor(9.0))
    assert wrapped.captures[0].finalized_params == [layer.weight, layer.weight]
    with gtp_cuda_graphs.track_gtp_capture_comms():
        pass  # Neither forward nor backward may leave the global tracker active.


def test_replay_publishes_prefetch_and_notifies_after_gradient_write(communication, monkeypatch):
    layer = _Layer(communication)
    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(layer)
    value = torch.ones(3, requires_grad=True)
    sum(output.sum() for output in wrapped(value)).backward()
    state = wrapped.captures[0]
    slot = SimpleNamespace(ready_event=_Event())
    state.wgrad_ring_slots = [slot]
    calls = []
    monkeypatch.setattr(
        gtp_te_cuda_graphs, "ensure_params_ready", lambda params: calls.append("published")
    )

    def notify():
        # The notification must run after the replayed backward wrote main_grad.
        calls.append((layer.weight.main_grad.item(), layer.weight.grad is None))

    layer.weight._grad_accum_hook = notify
    layer.weight.grad_added_to_main_grad = False

    class RecordedBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            assert calls == ["published"]
            return value * 2

        @staticmethod
        def backward(ctx, grad):
            assert slot.ready_event.waits == 1
            layer.weight.main_grad.fill_(13.0)
            layer.weight.grad = torch.ones_like(layer.weight)
            return grad * 2

    def graph(value, **kwargs):
        # GTP requires TE to wait for its entire graph before host ready hooks.
        assert kwargs.get("cuda_graph_event") is None
        return RecordedBackward.apply(value)

    resets = []
    graph.reset = lambda: resets.append(True)
    replay = wrapped.wrap_replay(graph, 0)
    communication.capturing.value = False
    layer.weight.main_grad.zero_()
    value = torch.ones(3, requires_grad=True)
    replay(value, cuda_graph_event=object()).sum().backward()

    assert calls == ["published", (13.0, True), (13.0, True)]
    assert layer.weight.grad_added_to_main_grad
    assert slot.ready_event.records == 1
    torch.testing.assert_close(value.grad, torch.full((3,), 2.0))
    replay.reset()
    assert resets == [True]


def test_forward_exception_releases_tracker(communication):
    class BrokenLayer(_Layer):
        def forward(self, value):
            super().forward(value)
            raise ValueError("forward failed")

    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(BrokenLayer(communication))
    with pytest.raises(ValueError, match="forward failed"):
        wrapped(torch.ones(3, requires_grad=True))
    with gtp_cuda_graphs.track_gtp_capture_comms():
        pass


def test_backward_exception_can_abort_capture_tracking(communication):
    class BrokenBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value * 2

        @staticmethod
        def backward(ctx, grad):
            raise ValueError("backward failed")

    class BrokenLayer(_Layer):
        def forward(self, value):
            return BrokenBackward.apply(super().forward(value)[0])

    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(BrokenLayer(communication))
    with pytest.raises(ValueError, match="backward failed"):
        wrapped(torch.ones(3, requires_grad=True)).sum().backward()
    wrapped.close()
    with gtp_cuda_graphs.track_gtp_capture_comms():
        pass


def test_training_capture_rejects_missing_input_backward_boundary(communication):
    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(_Layer(communication))
    with pytest.raises(ValueError, match="differentiable input"):
        wrapped(torch.ones(3))


def test_wrapper_preserves_child_eval_mode(communication):
    layer = _Layer(communication)
    layer.dropout = torch.nn.Dropout().eval()
    gtp_te_cuda_graphs.GTPTECudaGraphWrapper(layer)
    assert not layer.dropout.training


def test_replay_falls_back_when_original_training_state_changes(communication):
    layer = _Layer(communication)
    wrapped = gtp_te_cuda_graphs.GTPTECudaGraphWrapper(layer)
    sum(output.sum() for output in wrapped(torch.ones(3, requires_grad=True))).backward()
    replay = wrapped.wrap_replay(lambda value: value * 100, 0)
    layer.eval()
    with torch.no_grad():
        outputs = replay(torch.ones(3))
    assert isinstance(outputs, tuple)
    torch.testing.assert_close(outputs[0], torch.full((3,), 2.0))


def test_pipeline_graph_order_and_warmup_handoffs(communication, monkeypatch):
    layers = [_Layer(communication) for _ in range(3)]
    notifications, publications, warmup_hooks = [], [], []
    for index, layer in enumerate(layers):
        layer.weight._already_ag_drained = True
        layer.weight._grad_accum_hook = lambda index=index: notifications.append(index)
    monkeypatch.setattr(gtp_te_cuda_graphs, "initialize_graph_wgrad_rings", lambda: None)
    monkeypatch.setattr(gtp_te_cuda_graphs, "set_cuda_graph_mempool", lambda *args: None)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: (1, 1))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        gtp_te_cuda_graphs, "ensure_params_ready", lambda params: publications.append(tuple(params))
    )

    def capture(modules, sample_args, **kwargs):
        communication.capturing.value = False
        kwargs["pre_warmup_hook"]()
        for module in modules:
            # Model warmup consuming an incoming cross-graph readiness marker.
            module.module.weight._already_ag_drained = False
            sum(output.sum() for output in module(torch.ones(3, requires_grad=True))).backward()
        kwargs["post_warmup_hook"]()
        assert all(layer.weight._already_ag_drained for layer in layers)
        communication.capturing.value = True
        # Interleave chunks: chunk 1 has two layers, chunk 2 has one.
        outputs = []
        for index in (0, 1, 2, 0, 1, 2):
            outputs.append(modules[index](torch.ones(3, requires_grad=True)))
        for output in reversed(outputs):
            sum(tensor.sum() for tensor in output).backward()
        return tuple(lambda value: value * 2 for _ in sample_args)

    samples = tuple((torch.ones(3, requires_grad=True),) for _ in range(6))
    graphs = gtp_te_cuda_graphs.make_graphed_callables_with_gtp(
        capture,
        tuple(layers),
        samples,
        _num_layers_per_chunk=[2, 1],
        pre_warmup_hook=lambda: warmup_hooks.append("before"),
        post_warmup_hook=lambda: warmup_hooks.append("after"),
    )
    communication.capturing.value = False
    for graph in graphs:
        graph(torch.ones(3, requires_grad=True)).sum().backward()

    assert warmup_hooks == ["before", "after"]
    assert notifications == [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 2, 2]
    assert [id(params[0]) for params in publications] == [
        id(layers[index].prefetched) for index in (0, 1, 0, 1, 2, 2)
    ]
