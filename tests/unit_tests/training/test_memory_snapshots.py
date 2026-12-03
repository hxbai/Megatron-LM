# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Allocator diagnostics must survive an OOM outside the routine rank sample."""

from unittest.mock import Mock

import pytest

from megatron.training.config import ProfilingConfig
from megatron.training.utils import utils as memory_utils


@pytest.mark.parametrize("all_ranks,expected", [(False, False), (True, True)])
def test_oom_on_unsampled_rank(monkeypatch, all_ranks, expected):
    config = ProfilingConfig(
        record_memory_history=True,
        memory_history_all_ranks=all_ranks,
        memory_history_max_entries=500_000,
        profile_ranks=[0, 65],
        memory_snapshot_path="run.pickle",
    )
    record, attach, dump = Mock(), Mock(), Mock()
    monkeypatch.setattr(memory_utils, "safe_get_rank", lambda: 42)
    monkeypatch.setattr(memory_utils, "print_rank_0", Mock())
    monkeypatch.setattr(memory_utils.torch.cuda.memory, "_record_memory_history", record)
    monkeypatch.setattr(
        memory_utils.torch._C, "_cuda_attach_out_of_memory_observer", attach, raising=False
    )
    monkeypatch.setattr(memory_utils.torch.cuda.memory, "_dump_snapshot", dump)
    memory_utils.start_memory_history_recording(config)
    assert record.call_count == attach.call_count == int(expected)
    if expected:
        assert record.call_args.kwargs["trace_alloc_max_entries"] == 500_000
        attach.call_args.args[0](0, 1, 2, 3)
        dump.assert_called_once_with("run_oom_rank_42.pickle")


@pytest.mark.parametrize(
    "enabled,ranks,rank,backend,expected",
    [
        (False, [], 0, "nccl", False),
        (True, [0, 65], 42, "nccl", False),
        (True, [], 42, "nccl", True),
        (True, [0, 65], 65, "nccl", True),
        (True, [0, 65], 42, "fake", True),
    ],
)
def test_capture_snapshot_finishes_before_replay(
    monkeypatch, enabled, ranks, rank, backend, expected
):
    config = ProfilingConfig(
        record_memory_history=enabled, profile_ranks=ranks, memory_snapshot_path="run.pickle"
    )
    events = []
    monkeypatch.setattr(memory_utils, "safe_get_rank", lambda: rank)
    monkeypatch.setattr(memory_utils.torch.distributed, "get_backend", lambda: backend)
    monkeypatch.setattr(
        memory_utils.torch.cuda.memory, "_dump_snapshot", lambda path: events.append(("dump", path))
    )
    monkeypatch.setattr(
        memory_utils.torch.distributed, "barrier", lambda: events.append(("barrier",))
    )
    memory_utils.dump_memory_snapshot(config, phase="after_capture")
    expected_events = [("dump", f"run_after_capture_rank_{rank}.pickle")] if expected else []
    # Unsampled ranks must also wait, so their OOM cannot kill an unfinished dump.
    if enabled:
        expected_events.append(("barrier",))
    assert events == expected_events


def test_disabled_history_cannot_enable_all_rank_recording(monkeypatch):
    record, attach = Mock(), Mock()
    monkeypatch.setattr(memory_utils.torch.cuda.memory, "_record_memory_history", record)
    monkeypatch.setattr(
        memory_utils.torch._C, "_cuda_attach_out_of_memory_observer", attach, raising=False
    )
    memory_utils.start_memory_history_recording(
        ProfilingConfig(record_memory_history=False, memory_history_all_ranks=True)
    )
    record.assert_not_called()
    attach.assert_not_called()


@pytest.mark.parametrize("capacity", [0, -1])
def test_history_capacity_must_be_bounded(capacity):
    with pytest.raises(ValueError, match="memory_history_max_entries must be positive"):
        ProfilingConfig(memory_history_max_entries=capacity).validate()
