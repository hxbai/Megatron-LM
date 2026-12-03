# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Real multi-GPU TE capture and changed-input replay across two GTP layer graphs.

Run with torchrun --nproc-per-node=4 -m pytest -q on the deployed TE/GTP image.
Both async AG and async RS cross the layer boundary; compare output, dgrad, main_grad
and DDP-ready counts against eager GTP, including weight updates after capture.
"""

import pytest
import torch
import torch.distributed as dist

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires Transformer Engine >= 2.19", allow_module_level=True)

from transformer_engine.pytorch.graph import make_graphed_callables

from megatron.core.tensor_parallel.gtp_api import GTP_CONFIG, GTPChain, wait_async_comms
from megatron.core.tensor_parallel.gtp_te_cuda_graphs import make_graphed_callables_with_gtp
from tests.unit_tests.generalized_tensor_parallel.gtp_test_utils import (
    _make_gtp_linear,
    _torchrun_dist_init,
    reset_gtp_globals,
)


def test_te_gtp_graph_capture_replay_matches_eager(monkeypatch):
    if dist.get_world_size() not in (2, 4):
        pytest.skip("Run with 2 or 4 ranks to exercise GTP collectives")
    monkeypatch.setattr(GTP_CONFIG, "weight_prefetch", True)
    monkeypatch.setattr(GTP_CONFIG, "async_reduction", True)
    monkeypatch.setattr(GTP_CONFIG, "check_param_states", GTP_CONFIG.check_param_states)
    training_stream = torch.cuda.Stream()
    training_stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(training_stream):
            torch.manual_seed(1729)
            layers = [_make_gtp_linear(64, 64, dist.group.WORLD) for _ in range(2)]
            params = [layer.weight for layer in layers]
            ready_counts = [0, 0]
            for index, param in enumerate(params):
                param.chain_id = GTPChain.GRAPHED.value
                param.main_grad = torch.zeros_like(param)
                param.grad_added_to_main_grad = False

                def ready(index=index):
                    ready_counts[index] += 1

                param.register_grad_accum_hook(None, ready)

            def run_step(callables, step):
                for param in params:
                    param.main_grad.zero_()
                    param.grad = None
                    param.grad_added_to_main_grad = False
                ready_counts[:] = [0, 0]
                observations = []
                for microbatch in range(2):
                    value = (
                        (
                            torch.arange(256, device="cuda", dtype=torch.float32).reshape(4, 64)
                            / 256
                            + 0.01 * dist.get_rank()
                            + 0.02 * step
                            + 0.03 * microbatch
                        )
                        .to(torch.bfloat16)
                        .requires_grad_()
                    )
                    first, second = callables[microbatch]
                    output = second(first(value))
                    output.float().square().mean().backward()
                    observations.append((output.detach().clone(), value.grad.detach().clone()))
                wait_async_comms(graphed_only=True, finalize_after_drain=True)
                torch.cuda.synchronize()
                return observations, [param.main_grad.clone() for param in params], ready_counts[:]

            # Discover both forward/backward chain links before graph capture.
            for step in range(3):
                run_step([layers, layers], step)

            samples = tuple(
                (torch.ones(4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True),)
                for _ in range(4)
            )
            graphs = make_graphed_callables_with_gtp(
                make_graphed_callables,
                tuple(layers),
                samples,
                _order=[1, -1, 1, -1],
                _num_layers_per_chunk=[2],
                num_warmup_iters=1,
                allow_unused_input=True,
                clone_param_grads_on_return=False,
            )
            for step in range(3, 6):
                expected_outputs, expected_grads, expected_ready = run_step([layers, layers], step)
                outputs, grads, ready = run_step([graphs[:2], graphs[2:]], step)
                assert expected_ready == [
                    2,
                    2,
                ], f"Eager ready counts at step {step}: {expected_ready}"
                assert ready == [2, 2], f"Replay ready counts at step {step}: {ready}"
                for actual, expected in zip(outputs, expected_outputs):
                    for actual_tensor, expected_tensor in zip(actual, expected):
                        torch.testing.assert_close(
                            actual_tensor, expected_tensor, rtol=1e-2, atol=1e-3
                        )
                for actual, expected in zip(grads, expected_grads):
                    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)
                with torch.no_grad():
                    for param in params:
                        param.add_(param.main_grad, alpha=-0.01)
                if dist.get_rank() == 0:
                    print(
                        f"GTP TE step {step}: output/dgrad/main_grad parity passed; "
                        f"eager ready={expected_ready}, replay ready={ready}",
                        flush=True,
                    )
            for graph in graphs:
                graph.reset()
            torch.cuda.synchronize()
    finally:
        torch.cuda.current_stream().wait_stream(training_stream)
        torch.cuda.synchronize()
        from megatron.core.tensor_parallel.gtp_api import set_cuda_graph_mempool

        set_cuda_graph_mempool(None, None)
