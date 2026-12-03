# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GTP communication ownership at Transformer Engine's per-callable graph boundaries.

TE's capture-time hooks execute outside torch.cuda.graph. Communication joins must instead
run inside the callable and inside autograd.backward, before either capture context exits.
Unlike the local graph runner, this path joins all owned communication before returning to TE;
it does not release a replay stream early to overlap communication across graph boundaries.
"""

from dataclasses import dataclass, field
from functools import wraps
from itertools import chain

import torch
from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten

from megatron.core.tensor_parallel.gtp_api import (
    GTP_CONFIG,
    initialize_graph_wgrad_rings,
    is_graphed_chain,
    preserve_gtp_prefetch_state,
    set_cuda_graph_mempool,
    track_gtp_capture_comms,
    wait_async_comms,
)
from megatron.core.utils import ensure_params_ready


def _drain(comms, *, backward):
    """Close only graph-owned forks, while still inside the capturing graph context."""
    params, ag_streams, rs_streams = comms.get_comms_for_chains(is_graphed_chain)
    wait_async_comms(graphed_only=True, skip_rs=True, params=params)
    caller = torch.cuda.current_stream()
    for stream in ag_streams:
        caller.wait_stream(stream)
    if backward:
        wait_async_comms(graphed_only=True, finalize_after_drain=True, params=params)
        for stream in rs_streams:
            caller.wait_stream(stream)


@dataclass
class _ReplayState:
    params_to_ensure_ready: tuple = ()
    finalized_params: list = field(default_factory=list)
    wgrad_ring_slots: list = field(default_factory=list)
    completion_event: object = field(default_factory=lambda: torch.cuda.Event())

    def before_backward(self):
        for slot in self.wgrad_ring_slots:
            torch.cuda.current_stream().wait_event(slot.ready_event)

    def after_backward(self):
        # TE has joined its whole replay stream. Publish that completion before invoking a
        # DDP hook, which may immediately dispatch a bucket on another stream.
        self.completion_event.record()
        for slot in self.wgrad_ring_slots:
            slot.ready_event.record()
        for param in self.finalized_params:
            param._cudagraph_wgrad_ready_event = self.completion_event
            if hasattr(param, "grad_added_to_main_grad"):
                param.grad_added_to_main_grad = True
            param.grad = None
            hook = getattr(param, "_grad_accum_hook", None)
            if hook is not None:
                hook()


class _ReplayBoundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, before_backward, *values):
        ctx.state = state
        ctx.before_backward = before_backward
        return values

    @staticmethod
    def backward(ctx, *grads):
        if ctx.before_backward:
            ctx.state.before_backward()
        else:
            ctx.state.after_backward()
        return None, None, *grads


def _replay_boundary(values, state, *, before_backward):
    """Attach one autograd boundary without changing non-tensor arguments or the pytree."""
    flat, spec = tree_flatten(values)
    indices = [i for i, value in enumerate(flat) if torch.is_tensor(value) and value.requires_grad]
    if indices:
        tensors = _ReplayBoundary.apply(state, before_backward, *(flat[i] for i in indices))
        for index, tensor in zip(indices, tensors):
            flat[index] = tensor
    return tree_unflatten(flat, spec)


class GTPTECudaGraphWrapper(torch.nn.Module):
    """Capture adapter retaining the wrapped module's parameters and partial graph dispatch."""

    def __init__(self, module):
        super().__init__()
        self.module = module
        self.training = module.training
        self.captures = []
        self._backward_context = None

    def forward(self, *args, **kwargs):
        inputs = tree_flatten((args, kwargs))[0]
        if (
            self.training
            and torch.is_grad_enabled()
            and not any(torch.is_tensor(value) and value.requires_grad for value in inputs)
        ):
            raise ValueError("GTP TE training graphs require a differentiable input")

        state = _ReplayState()
        with track_gtp_capture_comms() as comms:
            outputs = self.module(*args, **kwargs)
            _drain(comms, backward=False)
        state.params_to_ensure_ready = tuple(comms.params_to_ensure_ready)
        if torch.cuda.is_current_stream_capturing():
            self.captures.append(state)

        def start_backward(grad):
            if self._backward_context is None:
                self._backward_context = track_gtp_capture_comms()
                backward_comms = self._backward_context.__enter__()

                def finish_backward():
                    try:
                        _drain(backward_comms, backward=True)
                        state.finalized_params = list(backward_comms.finalized_params)
                        state.wgrad_ring_slots = list(backward_comms.wgrad_ring_slots)
                    finally:
                        self.close()

                # A module backward hook can precede parameter gradient computation. The
                # engine callback runs after all nodes, but before TE exits its bwd graph.
                torch.autograd.Variable._execution_engine.queue_callback(finish_backward)
            return grad

        def register_backward(value):
            if torch.is_tensor(value) and value.requires_grad:
                value.register_hook(start_backward)
            return value

        return tree_map(register_backward, outputs)

    def close(self):
        """Release capture tracking, including when TE's backward raises before its callback."""
        if self._backward_context is not None:
            context, self._backward_context = self._backward_context, None
            context.__exit__(None, None, None)

    def wrap_replay(self, graph, microbatch):
        """Restore Python-side publication and gradient notifications around TE replay."""
        state = self.captures[microbatch]

        @wraps(graph)
        def replay(*args, **kwargs):
            if self.training == self.module.training:
                ensure_params_ready(state.params_to_ensure_ready)
                args, kwargs = _replay_boundary((args, kwargs), state, before_backward=False)
                if "cuda_graph_event" in kwargs:
                    # An offload event can be recorded before GTP's tail. TE must wait for the
                    # entire graph so our host-side DDP notification sees completed RS adds.
                    kwargs["cuda_graph_event"] = None
                outputs = graph(*args, **kwargs)
                return _replay_boundary(outputs, state, before_backward=True)
            kwargs.pop("cuda_graph_stream", None)
            kwargs.pop("cuda_graph_event", None)
            return self.module(*args, **kwargs)

        return replay


def make_graphed_callables_with_gtp(make_graphed_callables, modules, sample_args, **kwargs):
    """Adapt TE's pipeline-ordered capture without modifying TE or the original modules."""
    wrappers = tuple(GTPTECudaGraphWrapper(module) for module in modules)
    params = tuple(chain.from_iterable(module.parameters() for module in modules))
    GTP_CONFIG.check_param_states = False
    initialize_graph_wgrad_rings()
    pool = kwargs.setdefault("pool", torch.cuda.graph_pool_handle())
    set_cuda_graph_mempool(torch.cuda.current_device(), pool)
    if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
        torch.autograd.graph.set_override_stale_capture_stream(True)

    previous_pre_warmup = kwargs.get("pre_warmup_hook")
    previous_post_warmup = kwargs.get("post_warmup_hook")
    warmup_context = None

    def pre_warmup():
        nonlocal warmup_context
        if previous_pre_warmup is not None:
            previous_pre_warmup()
        wait_async_comms(graphed_only=True, skip_rs=True, params=params)
        warmup_context = preserve_gtp_prefetch_state(params)
        warmup_context.__enter__()

    def post_warmup():
        nonlocal warmup_context
        if warmup_context is not None:
            context, warmup_context = warmup_context, None
            context.__exit__(None, None, None)
        if previous_post_warmup is not None:
            previous_post_warmup()

    kwargs["pre_warmup_hook"] = pre_warmup
    kwargs["post_warmup_hook"] = post_warmup
    try:
        graphs = make_graphed_callables(wrappers, sample_args, **kwargs)
    finally:
        for wrapper in wrappers:
            wrapper.close()
        if warmup_context is not None:
            # Failed warmup must restore its flags without hiding the original exception
            # behind a live-handle check intended only for successful warmup.
            warmup_context.__exit__(RuntimeError, RuntimeError("TE warmup aborted"), None)

    # TE returns graphs in chunk -> microbatch -> layer order. Each wrapper sees its own
    # forwards in microbatch order even when the pipeline interleaves different chunks.
    num_layers_per_chunk = kwargs["_num_layers_per_chunk"]
    num_microbatches = len(sample_args) // len(modules)
    result = []
    offset = 0
    for num_layers in num_layers_per_chunk:
        for microbatch in range(num_microbatches):
            for layer in range(num_layers):
                result.append(wrappers[offset + layer].wrap_replay(graphs[len(result)], microbatch))
        offset += num_layers
    return tuple(result)
