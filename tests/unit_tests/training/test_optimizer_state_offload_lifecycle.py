# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Ordering between optimizer-state transfers, parameter staging, and backward."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.training import training


@pytest.mark.parametrize(
    "prefetch_after_finalize,finalizer_events",
    [(False, ["prefetch", "finalize"]), (True, ["finalize", "prefetch"])],
)
@pytest.mark.parametrize(
    "enabled,fraction,compact,mxfp8,expected_prefix",
    [
        (False, 1.0, False, False, ["zero-model", "zero-opt", "forward"]),
        (True, 0.0, False, False, ["zero-model", "zero-opt", "forward"]),
        (True, 1.0, False, False, ["offload-master", "zero-model", "zero-opt", "forward"]),
        (
            True,
            1.0,
            True,
            False,
            ["zero-model", "zero-opt", "ensure-master", "sync", "offload-master", "forward"],
        ),
        (
            True,
            1.0,
            False,
            True,
            ["offload-state", "zero-model", "zero-opt", "stage", "offload-master", "forward"],
        ),
        (
            True,
            1.0,
            True,
            True,
            [
                "zero-model",
                "zero-opt",
                "ensure-master",
                "sync",
                "offload-state",
                "stage",
                "offload-master",
                "forward",
            ],
        ),
    ],
)
def test_train_step_orders_state_transfers(
    monkeypatch,
    enabled,
    fraction,
    compact,
    mxfp8,
    expected_prefix,
    prefetch_after_finalize,
    finalizer_events,
):
    events = []
    config = SimpleNamespace(finalize_model_grads_func=lambda: events.append("finalize"))
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=enabled,
            optimizer_state_offload_fraction=fraction,
            optimizer_state_offload_prefetch_after_grad_finalize=prefetch_after_finalize,
        ),
        zero_grad=lambda: events.append("zero-opt"),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: compact,
        ensure_master_weights_for_pre_forward_param_sync=lambda: events.append("ensure-master"),
        start_param_sync_for_bucket_group_subset=lambda **kw: events.append("sync"),
        offload_optimizer_state_for_forward=lambda offload_master=True: events.append(
            "offload-master" if offload_master else "offload-state"
        ),
        prefetch_optimizer_state_for_gradient_finalization=lambda: events.append("prefetch"),
        chained_optimizers=[],
    )

    class DistributedOptimizer:
        ddp_config = SimpleNamespace(
            reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True
        )

        def _copy_main_params_to_param_buffer(self):
            events.append("stage")

    if mxfp8:
        optimizer.chained_optimizers.append(DistributedOptimizer())
    monkeypatch.setattr(training, "DistributedOptimizer", DistributedOptimizer)
    checkpoint = SimpleNamespace(
        **{
            f"save_{name}_interval": None
            for name in ("params", "activations", "tokens_per_expert", "wgrads", "dgrads")
        }
    )
    monkeypatch.setattr(
        training,
        "get_run_config",
        lambda: SimpleNamespace(checkpoint=checkpoint, train=SimpleNamespace(micro_batch_size=1)),
    )
    # Per-component DDP settings, not these deliberately disabled global flags, own staging.
    monkeypatch.setattr(
        training,
        "get_args",
        lambda: SimpleNamespace(
            reuse_grad_buf_for_mxfp8_param_ag=False,
            overlap_param_gather=False,
            seq_length=8,
            decoder_seq_length=None,
        ),
    )
    monkeypatch.setattr(training, "get_timers", Mock())
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(training, "_otel_sg_enabled", lambda *args: False)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(
        training, "_forward_backward_grad_context", lambda args: (nullcontext(), False)
    )
    monkeypatch.setattr(
        training,
        "get_rerun_state_machine",
        lambda: SimpleNamespace(should_run_forward_backward=lambda data: True),
    )
    monkeypatch.setattr(training.FullCudaGraphWrapper, "cuda_graph", {})
    model = [
        SimpleNamespace(
            zero_grad_buffer=lambda: events.append("zero-model"),
            remove_forward_pre_hook_handles={1: 1},
        )
    ]

    class StopAfterBackward(Exception):
        pass

    def forward_backward(**kwargs):
        events.append("forward")
        config.finalize_model_grads_func()
        raise StopAfterBackward

    with pytest.raises(StopAfterBackward):
        training.train_step(
            None, iter([]), model, optimizer, None, config, forward_backward, iteration=0
        )
    expected_finalizer_events = finalizer_events if enabled and fraction > 0 else ["finalize"]
    assert events == expected_prefix + expected_finalizer_events


@pytest.mark.parametrize("prefetch_after_finalize", [False, True])
def test_state_prefetch_preserves_custom_finalizer_and_replaces_optimizer(prefetch_after_finalize):
    events = []

    def finalize(*args, **kwargs):
        events.append("finalize")
        return "result"

    finalizer = Mock(spec=finalize, side_effect=finalize)
    config = SimpleNamespace(finalize_model_grads_func=finalizer)

    def make_optimizer():
        return SimpleNamespace(
            config=SimpleNamespace(
                chunked_optimizer_state_offload=True,
                optimizer_state_offload_prefetch_after_grad_finalize=prefetch_after_finalize,
            ),
            prefetch_optimizer_state_for_gradient_finalization=Mock(
                side_effect=lambda: events.append("prefetch")
            ),
        )

    first, second = make_optimizer(), make_optimizer()
    assert training._configure_optimizer_state_offload(config, first)
    wrapper = config.finalize_model_grads_func
    assert training._configure_optimizer_state_offload(config, first)
    assert config.finalize_model_grads_func is wrapper
    assert config.finalize_model_grads_func(1, force_all_reduce=True) == "result"
    first.prefetch_optimizer_state_for_gradient_finalization.assert_called_once_with()
    finalizer.assert_called_once_with(1, force_all_reduce=True)
    assert events == (
        ["finalize", "prefetch"] if prefetch_after_finalize else ["prefetch", "finalize"]
    )

    assert training._configure_optimizer_state_offload(config, second)
    config.finalize_model_grads_func(2)
    first.prefetch_optimizer_state_for_gradient_finalization.assert_called_once_with()
    second.prefetch_optimizer_state_for_gradient_finalization.assert_called_once_with()
    assert finalizer.call_count == 2

    # Reusing the config with offload disabled must remove the previous callback.
    second.config.chunked_optimizer_state_offload = False
    assert not training._configure_optimizer_state_offload(config, second)
    assert config.finalize_model_grads_func is finalizer


def test_deferred_state_prefetch_does_not_restore_masters_if_finalization_fails():
    failure = RuntimeError("gradient synchronization failed")
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_prefetch_after_grad_finalize=True,
        ),
        prefetch_optimizer_state_for_gradient_finalization=Mock(),
    )

    def finalize():
        optimizer.prefetch_optimizer_state_for_gradient_finalization.assert_not_called()
        raise failure

    config = SimpleNamespace(finalize_model_grads_func=finalize)
    assert training._configure_optimizer_state_offload(config, optimizer)
    with pytest.raises(RuntimeError) as caught:
        config.finalize_model_grads_func()
    assert caught.value is failure
    optimizer.prefetch_optimizer_state_for_gradient_finalization.assert_not_called()


@pytest.mark.parametrize("empty_level", [0, 1])
@pytest.mark.parametrize("prefetch_after_finalize", [False, True])
def test_train_step_empties_cache_before_deferred_late_prefetch(
    monkeypatch, empty_level, prefetch_after_finalize
):
    events = []
    config = SimpleNamespace(
        finalize_model_grads_func=lambda: events.append("finalize"),
        barrier_with_L1_time=False,
    )
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
            optimizer_state_offload_prefetch_after_grad_finalize=prefetch_after_finalize,
        ),
        zero_grad=lambda: events.append("zero-opt"),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        offload_optimizer_state_for_forward=lambda offload_master=True: events.append(
            "offload-master" if offload_master else "offload-state"
        ),
        prefetch_optimizer_state_for_gradient_finalization=lambda: events.append("prefetch"),
        step=lambda: (events.append("step") or (True, 0.0, 0)),
        chained_optimizers=[],
    )

    class StopAtStep(Exception):
        pass

    def stop_at_step():
        events.append("step")
        raise StopAtStep

    optimizer.step = stop_at_step

    checkpoint = SimpleNamespace(
        **{
            f"save_{name}_interval": None
            for name in ("params", "activations", "tokens_per_expert", "wgrads", "dgrads")
        }
    )
    monkeypatch.setattr(
        training,
        "get_run_config",
        lambda: SimpleNamespace(
            checkpoint=checkpoint,
            train=SimpleNamespace(micro_batch_size=1, empty_unused_memory_level=empty_level),
        ),
    )
    monkeypatch.setattr(
        training,
        "get_args",
        lambda: SimpleNamespace(
            reuse_grad_buf_for_mxfp8_param_ag=False,
            overlap_param_gather=False,
            seq_length=8,
            decoder_seq_length=None,
            vision_pretraining=False,
        ),
    )
    monkeypatch.setattr(training, "get_timers", lambda: (lambda *a, **kw: SimpleNamespace(start=lambda **k: None, stop=lambda: None)))
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(training, "_otel_sg_enabled", lambda *args: False)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(
        training, "_forward_backward_grad_context", lambda args: (nullcontext(), False)
    )
    rerun_calls = {"n": 0}

    def should_run(_data):
        rerun_calls["n"] += 1
        return rerun_calls["n"] == 1

    monkeypatch.setattr(
        training,
        "get_rerun_state_machine",
        lambda: SimpleNamespace(
            should_run_forward_backward=should_run,
            should_checkpoint_and_exit=lambda: (False, False, 0),
        ),
    )
    monkeypatch.setattr(training, "get_attr_wrapped_model", lambda m, attr: "pg")
    monkeypatch.setattr(training, "_get_samples_seen_in_iteration", lambda *a: 1)
    monkeypatch.setattr(training.torch.cuda, "empty_cache", lambda: events.append("empty-cache"))
    monkeypatch.setattr(training.FullCudaGraphWrapper, "cuda_graph", {})
    model = [
        SimpleNamespace(
            zero_grad_buffer=lambda: events.append("zero-model"),
            remove_forward_pre_hook_handles={},
        )
    ]

    def forward_backward(**kwargs):
        events.append("forward")
        config.finalize_model_grads_func()
        return []

    with pytest.raises(StopAtStep):
        training.train_step(
            None, iter([]), model, optimizer, None, config, forward_backward, iteration=0
        )

    tail = events[events.index("forward") + 1 :]
    if not prefetch_after_finalize:
        expected = ["prefetch", "finalize", "empty-cache", "step"] if empty_level >= 1 else ["prefetch", "finalize", "step"]
    elif empty_level >= 1:
        expected = ["finalize", "empty-cache", "prefetch", "step"]
    else:
        expected = ["finalize", "prefetch", "step"]
    assert tail == expected


def test_configure_offload_updates_wrapper_when_defer_flag_changes():
    events = []
    config = SimpleNamespace(finalize_model_grads_func=lambda: events.append("finalize"))
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
            optimizer_state_offload_prefetch_after_grad_finalize=True,
        ),
        prefetch_optimizer_state_for_gradient_finalization=lambda: events.append("prefetch"),
    )

    assert training._configure_optimizer_state_offload(
        config, optimizer, defer_late_prefetch_until_empty_cache=False
    )
    config.finalize_model_grads_func()
    assert events == ["finalize", "prefetch"]

    events.clear()
    assert training._configure_optimizer_state_offload(
        config, optimizer, defer_late_prefetch_until_empty_cache=True
    )
    config.finalize_model_grads_func()
    assert events == ["finalize"]


@pytest.mark.parametrize("prefetch_after_finalize", [False, True])
@pytest.mark.parametrize("empty_level", [0, 1, 2])
@pytest.mark.parametrize("captured", [False, True])
def test_train_step_full_iteration_cg_defers_state_prefetch_outside_fb(
    monkeypatch, prefetch_after_finalize, empty_level, captured
):
    """Under full_iteration CUDA graphs, optimizer state prefetch must run outside forward_backward,
    warmup/capture iterations offload masters and clear cross-stream cache at level >= 1, and
    captured steady-state replay keeps masters resident while skipping level-1 empty_cache."""
    events = []

    class StopAtStep(Exception):
        pass

    config = SimpleNamespace(
        cuda_graph_impl="full_iteration",
        finalize_model_grads_func=lambda: events.append("finalize"),
        barrier_with_L1_time=False,
        log_max_attention_logit=False,
    )
    optimizer = SimpleNamespace(
        config=SimpleNamespace(
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_fraction=1.0,
            optimizer_state_offload_prefetch_after_grad_finalize=prefetch_after_finalize,
        ),
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: False,
        offload_optimizer_state_for_forward=lambda offload_master=True: events.append(
            ("offload", offload_master)
        ),
        zero_grad=lambda: events.append("zero-opt"),
        prefetch_optimizer_state_for_gradient_finalization=lambda: events.append("prefetch"),
        step=lambda: (_ for _ in ()).throw(StopAtStep()),
    )

    monkeypatch.setattr(
        training,
        "get_args",
        lambda: SimpleNamespace(
            seq_length=8,
            decoder_seq_length=8,
            vision_pretraining=False,
            vision_pretraining_type=None,
            modelopt_enabled=False,
        ),
    )
    monkeypatch.setattr(
        training,
        "get_run_config",
        lambda: SimpleNamespace(
            train=SimpleNamespace(micro_batch_size=1, empty_unused_memory_level=empty_level),
            checkpoint=SimpleNamespace(
                save_params_interval=None,
                save_activations_interval=None,
                save_tokens_per_expert_interval=None,
                save_wgrads_interval=None,
                save_dgrads_interval=None,
            ),
            model=SimpleNamespace(transformer=SimpleNamespace(qk_clip=False)),
        ),
    )
    monkeypatch.setattr(
        training,
        "get_timers",
        lambda: (lambda *a, **kw: SimpleNamespace(start=lambda **k: None, stop=lambda: None)),
    )
    monkeypatch.setattr(training, "get_num_microbatches", lambda: 1)
    monkeypatch.setattr(training, "_otel_sg_enabled", lambda *args: False)
    monkeypatch.setattr(training, "has_nvidia_modelopt", False)
    monkeypatch.setattr(
        training, "_forward_backward_grad_context", lambda args: (nullcontext(), False)
    )
    rerun_calls = {"n": 0}

    def should_run(_data):
        rerun_calls["n"] += 1
        return rerun_calls["n"] == 1

    monkeypatch.setattr(
        training,
        "get_rerun_state_machine",
        lambda: SimpleNamespace(
            should_run_forward_backward=should_run,
            should_checkpoint_and_exit=lambda: (False, False, 0),
        ),
    )
    monkeypatch.setattr(training, "get_attr_wrapped_model", lambda m, attr: "pg")
    monkeypatch.setattr(training, "_get_samples_seen_in_iteration", lambda *a: 1)
    monkeypatch.setattr(training.torch.cuda, "synchronize", lambda: events.append("sync"))
    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(training.torch.cuda, "empty_cache", lambda: events.append("empty-cache"))
    monkeypatch.setattr(
        training.FullCudaGraphWrapper,
        "cuda_graph",
        {"training": object() if captured else None},
    )
    model = [
        SimpleNamespace(
            zero_grad_buffer=lambda: events.append("zero-model"),
            remove_forward_pre_hook_handles={},
        )
    ]

    def forward_backward(**kwargs):
        events.append("fb-start")
        config.finalize_model_grads_func()
        events.append("fb-end")
        return []

    with pytest.raises(StopAtStep):
        training.train_step(
            None, iter([]), model, optimizer, None, config, forward_backward, iteration=0
        )

    head = events[: events.index("fb-start")]
    expected_head = [("offload", not captured), "zero-model", "zero-opt"]
    if not captured and empty_level >= 1:
        expected_head.extend(["sync", "empty-cache"])
    assert head == expected_head

    fb_segment = events[events.index("fb-start") : events.index("fb-end") + 1]
    assert fb_segment == ["fb-start", "finalize", "fb-end"]

    tail = events[events.index("fb-end") + 1 :]
    expect_post_empty_cache = empty_level >= 2 or (empty_level >= 1 and not captured)
    expected_tail = ["empty-cache", "prefetch"] if expect_post_empty_cache else ["prefetch"]
    assert tail == expected_tail


