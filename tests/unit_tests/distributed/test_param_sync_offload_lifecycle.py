# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""A completed LayerWise gather stays usable while its masters are offloaded."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.distributed.param_and_grad_buffer import _ParamAndGradBucketGroup


def _published_bucket(*, pinned):
    return SimpleNamespace(
        param_gather_handle=None,
        param_gather_dispatched=True,
        param_gather_pinned_before_master_offload=pinned,
    )


def test_aligned_param_sync_preserves_gather_before_master_offload():
    compact = _published_bucket(pinned=True)
    sibling = _published_bucket(pinned=False)
    dispatched = []

    def start(bucket_group, force_sync):
        assert bucket_group is not compact, "compact gather would read offloaded masters"
        dispatched.append(bucket_group)

    ddp = SimpleNamespace(
        bucket_groups=[compact],
        expert_parallel_bucket_groups=[sibling],
        overlap_param_gather_with_optimizer_step=False,
        _start_bucket_group_param_sync=start,
    )
    # Aligned pipeline schedules and repeated consumers may revisit the same model chunk.
    DistributedDataParallel.start_param_sync(ddp)
    DistributedDataParallel.start_param_sync(ddp)
    assert dispatched == [sibling, sibling]
    assert compact.param_gather_dispatched
    assert compact.param_gather_pinned_before_master_offload


@pytest.mark.parametrize("override", ["force_sync", "force_dispatch"])
def test_explicit_param_sync_can_refresh_published_weights(override):
    compact = _published_bucket(pinned=True)
    start = Mock()
    ddp = SimpleNamespace(
        bucket_groups=[compact],
        expert_parallel_bucket_groups=[],
        overlap_param_gather_with_optimizer_step=False,
        _start_bucket_group_param_sync=start,
    )
    DistributedDataParallel.start_param_sync(ddp, **{override: True})
    start.assert_called_once_with(compact, force_sync=override == "force_sync")


def test_sibling_staging_resets_only_its_own_param_gather():
    compact = _published_bucket(pinned=True)
    sibling = _published_bucket(pinned=False)
    ddp = SimpleNamespace(bucket_groups=[compact], expert_parallel_bucket_groups=[sibling])

    DistributedDataParallel.reset_param_sync_dispatch_state(ddp, bucket_groups=[sibling])
    assert not sibling.param_gather_dispatched
    assert compact.param_gather_dispatched
    assert compact.param_gather_pinned_before_master_offload

    DistributedDataParallel.reset_param_sync_dispatch_state(ddp)
    assert not compact.param_gather_dispatched
    assert not compact.param_gather_pinned_before_master_offload


def test_param_gather_reset_rejects_inflight_collective():
    bucket = _published_bucket(pinned=True)
    bucket.param_gather_handle = object()
    ddp = SimpleNamespace(bucket_groups=[bucket], expert_parallel_bucket_groups=[])
    with pytest.raises(AssertionError, match="still in flight"):
        DistributedDataParallel.reset_param_sync_dispatch_state(ddp)
    assert bucket.param_gather_dispatched
    assert bucket.param_gather_pinned_before_master_offload


def test_new_param_gather_clears_old_master_offload_pin():
    bucket = _published_bucket(pinned=True)
    bucket.ddp_config = SimpleNamespace(
        param_sync_via_bucket_group=True, overlap_param_gather=True, use_distributed_optimizer=False
    )
    bucket.intra_distributed_optimizer_instance_size = 1
    _ParamAndGradBucketGroup.start_param_sync(bucket)
    assert bucket.param_gather_dispatched
    assert not bucket.param_gather_pinned_before_master_offload


def test_grad_finalization_expires_published_param_gather():
    bucket = _published_bucket(pinned=True)
    bucket.ddp_config = SimpleNamespace(overlap_grad_reduce=True)
    bucket.grad_reduce_finished = True
    _ParamAndGradBucketGroup.finish_grad_sync(bucket)
    assert not bucket.param_gather_dispatched
    assert not bucket.param_gather_pinned_before_master_offload
