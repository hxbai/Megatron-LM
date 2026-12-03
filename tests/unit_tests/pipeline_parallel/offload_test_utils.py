# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Observers for the production activation offload copy operations."""

from collections import Counter


def record_offload_transfers(monkeypatch):
    """Count actual copy bytes while preserving the real offload/reload operations."""
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import ChunkOffloadHandler

    counts = Counter()
    offload = ChunkOffloadHandler.offload
    reload = ChunkOffloadHandler.reload

    def record_d2h(handler, *args, **kwargs):
        state = offload(handler, *args, **kwargs)
        backup = state[1]
        counts["d2h_bytes"] += backup.numel() * backup.element_size()
        return state

    def record_h2d(handler, state, *args, **kwargs):
        backup = state[1]
        size = backup.numel() * backup.element_size()
        tensor = reload(handler, state, *args, **kwargs)
        counts["h2d_bytes"] += size
        return tensor

    monkeypatch.setattr(ChunkOffloadHandler, "offload", record_d2h)
    monkeypatch.setattr(ChunkOffloadHandler, "reload", record_h2d)
    return counts
