# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

import logging
import os

import torch

from megatron.core._rank_utils import safe_get_rank
from megatron.training.config import ProfilingConfig
from megatron.training.utils.common_utils import print_rank_0

logger = logging.getLogger(__name__)


def start_memory_history_recording(profiling: ProfilingConfig | None) -> None:
    """Enable the CUDA caching allocator trace so memory snapshots contain history.

    ``torch.cuda.memory._snapshot()`` only includes allocation/free events and
    Python stack context after ``_record_memory_history()`` has been enabled.
    Without this call, dumped snapshots contain only the current live
    allocations — no timeline, no call sites.

    Must be invoked before model construction so every tensor allocation is
    captured. ``profile_ranks`` selects recording ranks unless
    ``memory_history_all_ranks`` enables OOM diagnostics beyond that sample.
    """
    if profiling is None or not profiling.record_memory_history:
        return
    if not profiling.memory_history_all_ranks and len(profiling.profile_ranks) != 0:
        if safe_get_rank() not in profiling.profile_ranks:
            return

    torch.cuda.memory._record_memory_history(
        True,
        trace_alloc_max_entries=profiling.memory_history_max_entries,
        # Record the Python stack at each event — lets memory_viz show call sites.
        trace_alloc_record_context=True,
    )

    def _oom_observer(device: int, alloc: int, device_alloc: int, device_free: int) -> None:
        """Dump a snapshot on OOM so we can inspect what was live at the failure."""
        rank = safe_get_rank()
        base, ext = os.path.splitext(profiling.memory_snapshot_path)
        filename = f"{base}_oom_rank_{rank}{ext}"
        torch.cuda.memory._dump_snapshot(filename)
        # logger.info so the message reaches stderr on any profiled rank, not just rank 0.
        logger.info(f"[OOM] rank {rank} saved memory snapshot to {filename}")

    torch._C._cuda_attach_out_of_memory_observer(_oom_observer)
    print_rank_0(
        f"Memory history recording enabled (rank {safe_get_rank()}); "
        f"snapshots will be written to '{profiling.memory_snapshot_path}'."
    )


def dump_memory_snapshot(profiling: ProfilingConfig | None, *, phase: str) -> None:
    """Save a named boundary before any rank can advance to a failing replay.

    Every rank must call this function with the same profiling configuration.
    Routine dumps remain limited to ``profile_ranks`` even when all-rank OOM
    recording is enabled. The barrier protects sampled writers from another
    rank failing and terminating the distributed step before their files close.
    """
    if profiling is None or not profiling.record_memory_history:
        return

    rank = safe_get_rank()
    if (
        not profiling.profile_ranks
        or rank in profiling.profile_ranks
        or torch.distributed.get_backend() == 'fake'
    ):
        base, ext = os.path.splitext(profiling.memory_snapshot_path)
        filename = f"{base}_{phase}_rank_{rank}{ext}"
        torch.cuda.memory._dump_snapshot(filename)
        logger.info("[Memory snapshot] rank %s saved %s to %s", rank, phase, filename)

    torch.distributed.barrier()
