# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from types import SimpleNamespace

import pytest

from megatron.core.optimizer.optimizer_config import OptimizerConfig
from megatron.training.config.container import PretrainConfigContainer


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"cuda_graph_impl": "full_iteration"}, None),
        ({"optimizer_cuda_graph": True}, "optimizer CUDA graphs"),
        ({"async_save": True}, "async optimizer saves"),
        ({"ckpt_format": "torch"}, "torch_dist optimizer checkpoint"),
        ({"ckpt_convert_format": "torch"}, "torch_dist optimizer checkpoint"),
        ({"use_megatron_fsdp": True}, "Megatron-FSDP"),
        ({}, None),
        ({"fraction": 0.0, "cuda_graph_impl": "full_iteration", "async_save": True}, None),
        ({"save_optim": False, "load_optim": False, "ckpt_format": "torch"}, None),
    ],
)
def test_typed_offload_runtime_policy(overrides, error):
    policy = dict(
        cuda_graph_impl="none",
        optimizer_cuda_graph=False,
        async_save=False,
        ckpt_format="torch_dist",
        ckpt_convert_format=None,
        use_megatron_fsdp=False,
        fraction=1.0,
        save_optim=True,
        load_optim=True,
    )
    policy.update(overrides)
    optimizer = OptimizerConfig(
        optimizer="adam",
        bf16=True,
        use_distributed_optimizer=True,
        optimizer_cuda_graph=policy["optimizer_cuda_graph"],
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_fraction=policy["fraction"],
    )
    cfg = SimpleNamespace(
        optimizer=optimizer,
        model=SimpleNamespace(
            transformer=SimpleNamespace(cuda_graph_impl=policy["cuda_graph_impl"])
        ),
        ddp=SimpleNamespace(use_megatron_fsdp=policy["use_megatron_fsdp"]),
        checkpoint=SimpleNamespace(
            **{
                key: policy[key]
                for key in (
                    "ckpt_format",
                    "ckpt_convert_format",
                    "save_optim",
                    "load_optim",
                    "async_save",
                )
            }
        ),
    )
    if error is not None:
        with pytest.raises(ValueError, match=error):
            PretrainConfigContainer.validate_optimizer_state_offload(cfg)
    else:
        PretrainConfigContainer.validate_optimizer_state_offload(cfg)
