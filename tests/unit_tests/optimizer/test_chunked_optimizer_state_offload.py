# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Adapted from https://github.com/yuzhongw-nvidia/Megatron-LM
# Revision: 6564c4a7f2b5d9ce506737770f8c8520bb823ffa; license: BSD-3-Clause.

"""CPU planner/lifecycle regressions and CUDA staging regressions for optimizer offload."""

import logging
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload import (
    ChunkedOptimizerStateOffloader,
    OptimizerStateChunk,
    _PinnedHostArena,
)
from megatron.core.optimizer.emerging_optimizers import offload_chunk_partition_key
from megatron.core.optimizer.optimizer import (
    ChainedOptimizer,
    Float16OptimizerWithFloat16Params,
    FP32Optimizer,
)
from megatron.core.optimizer.optimizer_config import OptimizerConfig


def _chunk_planner(chunk_size_bytes, partition_key=None):
    """A ChunkedOptimizerStateOffloader with only the byte-planning state populated."""

    manager = object.__new__(ChunkedOptimizerStateOffloader)
    manager.chunk_size_bytes = chunk_size_bytes
    manager._state_bytes_per_param = 1
    manager._optimizer_owned_master_dtypes = {}
    manager._chunk_partition_key = partition_key
    manager.optimizer = SimpleNamespace()
    return manager


def _tagged_params(spec):
    """Parameters from ``[(numel, expert_tp), ...]``; ``expert_tp`` is the MCore expert tag."""

    params = []
    for numel, expert_tp in spec:
        param = nn.Parameter(torch.empty(numel))
        param.expert_tp = expert_tp
        params.append(param)
    return tuple(params)


def _chunk_shapes(chunks):
    return [tuple(param.numel() for param in chunk.params) for chunk in chunks]


def test_oversized_atomic_state_chunks_log_once():
    """A soft chunk target overflow is visible without splitting optimizer parameters."""

    manager = object.__new__(ChunkedOptimizerStateOffloader)
    manager.chunk_size_bytes = 1024**2
    manager._state_bytes_per_param = torch.float32.itemsize
    manager._optimizer_owned_master_dtypes = {}
    manager.optimizer = SimpleNamespace()
    params = tuple(nn.Parameter(torch.empty(numel)) for numel in (300_000, 400_000, 10))

    with mock.patch(
        "megatron.core.optimizer.cpu_offloading.chunked_optimizer_state_offload.log_single_rank"
    ) as log:
        chunks = manager._build_chunks(params)

    assert [[id(param) for param in chunk.params] for chunk in chunks] == [
        [id(param)] for param in params
    ]
    log.assert_called_once()
    _, level, _, target_mib, oversized_count, largest_mib, optimizer_name = log.call_args.args
    assert level == logging.WARNING
    assert target_mib == 1.0
    assert oversized_count == 2
    assert largest_mib == pytest.approx(400_000 * torch.float32.itemsize / 1024**2)
    assert optimizer_name == "SimpleNamespace"


def test_chunk_partition_key_gives_every_partition_its_own_chunks():
    """Ranks with different dense bytes must pack the (shared) expert parameters identically.

    The duplicated-GTP Muon step batches the parameters of one chunk and issues one all-gather
    per batch over the expert GTP remat group, whose ranks own different dense parameters. Two
    such ranks are modelled here: a dense prefix of 150 or 30 bytes before the same four expert
    weights, with 200-byte chunks. Byte packing alone splits the experts as (3, 1) on one rank
    and (2, 2) on the other; with the partition key both ranks produce the same expert chunks.
    """

    experts = [(60, True)] * 4
    rank_a = _tagged_params([(100, False), (50, False)] + experts)
    rank_b = _tagged_params([(30, False)] + experts)

    plain = [_chunk_shapes(_chunk_planner(200)._build_chunks(p)) for p in (rank_a, rank_b)]
    assert plain == [[(100, 50), (60, 60, 60), (60,)], [(30, 60, 60), (60, 60)]]

    keyed = [
        _chunk_shapes(_chunk_planner(200, offload_chunk_partition_key)._build_chunks(p))
        for p in (rank_a, rank_b)
    ]
    assert keyed == [[(100, 50), (60, 60, 60), (60,)], [(30,), (60, 60, 60), (60,)]]
    assert keyed[0][1:] == keyed[1][1:]


def test_chunk_partition_key_separates_a_dense_run_that_follows_the_experts():
    """A boundary falls at every key change, not only at the first one."""

    params = _tagged_params([(10, False), (10, True), (10, True), (10, False), (10, False)])
    chunks = _chunk_planner(100, offload_chunk_partition_key)._build_chunks(params)
    assert _chunk_shapes(chunks) == [(10,), (10, 10), (10, 10)]
    assert [tuple(p.expert_tp for p in c.params) for c in chunks] == [
        (False,),
        (True, True),
        (False, False),
    ]


def test_partial_offload_selection_stops_only_between_partition_runs():
    """A byte budget must not cut a run of equal keys at a rank-dependent position."""

    params = _tagged_params([(100, False), (60, True), (60, True), (60, True), (20, False)])
    manager = _chunk_planner(0, offload_chunk_partition_key)
    manager._params = params
    manager.offload_fraction = 0.5  # 150 of 300 bytes: lands inside the expert run
    manager._explicit_master_param_ids = set()
    manager._optimizer_owned_master_dtypes = {}

    selected = manager._select_params_for_offload()
    assert tuple(p.numel() for p in selected) == (100, 60, 60, 60)

    manager._chunk_partition_key = None
    selected = manager._select_params_for_offload()
    assert tuple(p.numel() for p in selected) == (100, 60)


def test_mcore_offload_chunk_partition_key_is_the_expert_tp_tag():
    dense = nn.Parameter(torch.empty(1))
    expert = nn.Parameter(torch.empty(1))
    expert.expert_tp = True
    assert offload_chunk_partition_key(dense) is False
    assert offload_chunk_partition_key(expert) is True


def test_h2d_targets_record_the_transfer_stream():
    """State and master allocations remain live if an update exits before its H2D completes."""

    class FakeTensor:
        def __init__(self, *, is_cuda=False, pinned=False):
            self.is_cuda = is_cuda
            self.pinned = pinned
            self.recorded_streams = []

        def is_pinned(self):
            return self.pinned

        def copy_(self, source, non_blocking=False):
            return self

        def record_stream(self, stream):
            self.recorded_streams.append(stream)

    class FakeEvent:
        def __init__(self):
            self.recorded_stream = None

        def record(self, stream):
            self.recorded_stream = stream

    h2d_stream = object()
    state_param = object()
    state_cpu = FakeTensor(pinned=True)
    state_gpu = FakeTensor(is_cuda=True)
    state_manager = object.__new__(ChunkedOptimizerStateOffloader)
    state_manager._h2d_stream = h2d_stream
    state_manager._state_staging_views = lambda chunk: [
        (state_param, "moment", state_cpu, state_gpu)
    ]
    state_manager._order_h2d_after_source_streams = lambda: None
    state_manager.optimizer = SimpleNamespace(state={state_param: {}})

    class FakeParam:
        pass

    master_param = FakeParam()
    master_cpu = FakeTensor(pinned=True)
    master_gpu = FakeTensor(is_cuda=True)
    master_param.data = master_cpu
    master_manager = object.__new__(ChunkedOptimizerStateOffloader)
    master_manager._selected_params = (master_param,)
    master_manager._master_h2d_pending = {}
    master_manager._master_h2d_events = {}
    master_manager._explicit_master_param_ids = {id(master_param)}
    master_manager._master_weights_resident = True
    master_manager._param_devices = {master_param: object()}
    master_manager._cpu_master = {}
    master_manager._h2d_stream = h2d_stream
    master_manager._validate_master_storage = lambda: None
    master_manager._order_h2d_after_source_streams = lambda: None
    master_manager.optimizer = SimpleNamespace(state={master_param: {}})

    with (
        mock.patch.object(torch.cuda, "stream", side_effect=lambda stream: nullcontext()),
        mock.patch.object(torch.cuda, "Event", side_effect=FakeEvent),
        mock.patch.object(torch, "empty_like", return_value=master_gpu),
    ):
        state_manager._prefetch_state(object())
        master_manager._schedule_master_h2d()

    assert state_gpu.recorded_streams == [h2d_stream]
    assert master_gpu.recorded_streams == [h2d_stream]


def test_initialize_state_for_loading_requires_an_initializer():
    """A missing external optimizer initializer must fail instead of silently skipping state."""

    manager = object.__new__(ChunkedOptimizerStateOffloader)

    with pytest.raises(RuntimeError, match="requires an optimizer state initializer"):
        manager.initialize_state_for_loading(None, object())


def test_pinned_arena_carves_exact_size_aligned_views_from_power_of_two_blocks():
    """Buffers share blocks, keep exact shapes, stay 256-byte aligned, and oversized requests
    get a dedicated power-of-two block; nothing is rounded per tensor."""

    blocks = []

    def pageable_block(nbytes):
        blocks.append(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8)

    arena = _PinnedHostArena(block_bytes=1 << 20, block_allocator=pageable_block)
    a = arena.allocate((100, 7), torch.float32)  # 2800 B -> padded 2816
    b = arena.allocate((3,), torch.bfloat16)  # 6 B -> padded 256
    big = arena.allocate((300_000,), torch.float32)  # 1.2 MB > block -> dedicated 2 MiB

    assert a.shape == (100, 7) and a.dtype == torch.float32
    assert b.shape == (3,) and b.dtype == torch.bfloat16
    assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    assert b.data_ptr() - a.data_ptr() == 2816
    assert big.untyped_storage().nbytes() == 2 << 20
    assert blocks == [1 << 20, 2 << 20]
    assert arena.allocated_bytes == 2800 + 6 + 1_200_000
    assert arena.reserved_bytes == (1 << 20) + (2 << 20)

    # Filling the first block moves to a second one; the tail of the first stays unused.
    c = arena.allocate((1 << 20 - 2,), torch.float32)  # exactly 1 MiB - 2816 does not fit
    assert c.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
    assert blocks[-1] == 1 << 20

    a.fill_(1.5)
    b.fill_(2.0)
    assert float(a.sum()) == 1050.0 and float(b.float().sum()) == 6.0

    with pytest.raises(ValueError, match="power of two"):
        _PinnedHostArena(block_bytes=3 << 20, block_allocator=pageable_block)


def test_chained_step_prefetch_follows_each_child_deferral_policy():
    """The chain-level step prefetch must not stage a chunk for children deferred to step."""

    calls = []
    children = [
        SimpleNamespace(
            prefetch_optimizer_state_for_gradient_finalization=lambda name=name: calls.append(name),
            prefetch_optimizer_state_for_step=lambda name=name: calls.append(f"eager:{name}"),
        )
        for name in ("first", "deferred")
    ]
    chain = object.__new__(ChainedOptimizer)
    chain.chained_optimizers = children

    chain.prefetch_optimizer_state_for_step()

    assert calls == ["first", "deferred"]


def test_chained_optimizer_forwards_master_residency_assertion():
    """Chain assertions reach every child while inherited lifecycle defaults remain safe."""

    calls = []

    class FakeOptimizer:
        def __init__(self, config, name):
            self.config = config

            self.name = name

        def assert_master_weights_resident(self, operation):
            calls.append((self.name, operation))

    config = object()
    optimizer = ChainedOptimizer(
        [FakeOptimizer(config, 'layerwise'), FakeOptimizer(config, 'distributed')]
    )

    assert optimizer._optimizer_state_offloader is None
    optimizer.assert_master_weights_resident("test")
    assert calls == [('layerwise', 'test'), ('distributed', 'test')]
    optimizer.set_optimizer_state_offload_deferred_lifecycle(
        state_prefetch_to_step=False, master_offload_for_param_sync=False
    )
    assert not optimizer._defer_optimizer_state_prefetch_to_step
    assert not optimizer._defer_optimizer_master_offload_for_param_sync


def test_chained_master_restore_targets_only_pre_forward_sync_children():
    """A compact Muon pre-forward restore must not pull sibling DistOpt masters back."""

    events = []

    class FakeOptimizer:
        def __init__(self, config, name, requires_sync):
            self.config = config
            self.name = name
            self.requires_sync = requires_sync

        def optimizer_state_offload_requires_pre_forward_param_sync(self):
            checks.append(self.name)
            return self.requires_sync

        def ensure_master_weights_for_pre_forward_param_sync(self):
            if self.optimizer_state_offload_requires_pre_forward_param_sync():
                events.append(self.name)

    config = object()
    checks = []
    optimizer = ChainedOptimizer(
        [FakeOptimizer(config, "layerwise", True), FakeOptimizer(config, "distributed", False)]
    )

    optimizer.ensure_master_weights_for_pre_forward_param_sync()

    assert events == ["layerwise"]
    assert checks == ["layerwise", "distributed"]


def test_chained_general_master_restore_targets_all_children():
    """The general chain API preserves the leaf contract by restoring every child."""

    events = []

    class FakeOptimizer:
        def __init__(self, config, name):
            self.config = config
            self.name = name

        def ensure_master_weights_for_param_sync(self):
            events.append(self.name)

    config = object()
    optimizer = ChainedOptimizer(
        [FakeOptimizer(config, "layerwise"), FakeOptimizer(config, "distributed")]
    )

    optimizer.ensure_master_weights_for_param_sync()

    assert events == ["layerwise", "distributed"]


def test_pre_forward_sync_requirement_requires_subset_implementation():
    """A leaf declaring pre-forward sync must implement its bucket-subset dispatch."""

    optimizer = object.__new__(FP32Optimizer)
    optimizer._defer_optimizer_master_offload_for_param_sync = True

    with pytest.raises(NotImplementedError, match="must override"):
        optimizer.start_param_sync_for_bucket_group_subset(force_sync=True)


def test_fp32_ready_grad_step_rejects_chunked_state_offloader():
    """The unsupported common-base FP32 entry point must not bypass its manager."""

    optimizer = object.__new__(FP32Optimizer)
    optimizer.is_stub_optimizer = False
    optimizer._optimizer_state_offloader = object()

    with pytest.raises(RuntimeError, match="FP32Optimizer.step_with_ready_grads"):
        optimizer.step_with_ready_grads()


def test_offloader_rejects_two_master_storage_schemes():
    """One wrapped optimizer cannot alias explicit and optimizer-owned master slots."""

    param = nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([param], lr=0.1)
    optimizer.master_weights = True
    with pytest.raises(ValueError, match="both MCore-owned master parameters"):
        ChunkedOptimizerStateOffloader(
            optimizer=optimizer,
            master_params=[param],
            chunk_size_bytes=0,
            offload_fraction=1.0,
            state_dtypes=(torch.float32,),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cpu_buffers_are_pinned_views_of_shared_blocks():
    """Offloaded masters and states land in pinned arena blocks, not one allocation per tensor."""

    params = [nn.Parameter(torch.full((1000,), float(i), device="cuda")) for i in range(3)]
    optimizer = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=params,
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
        pinned_block_bytes=1 << 20,
    )
    manager.synchronize_for_checkpoint()

    masters = [manager._cpu_master[p] for p in params]
    states = [manager._cpu_state[p]["momentum_buffer"] for p in params]
    assert all(t.is_pinned() and t.shape == (1000,) for t in masters + states)
    # Six 4000-byte buffers fit in one 1 MiB block: one storage, six 4096-byte-aligned slices.
    storages = {t.untyped_storage().data_ptr() for t in masters + states}
    assert len(storages) == 1
    assert manager._pinned_arena.reserved_bytes == 1 << 20
    assert manager._pinned_arena.allocated_bytes == 6 * 4000
    for i, (master, state) in enumerate(zip(masters, states)):
        torch.testing.assert_close(master, torch.full((1000,), float(i) - 0.1))
        torch.testing.assert_close(state, torch.ones(1000))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_transfer_stream_adoption_is_idempotent_after_first_use():
    """Re-adopting the current stream pair is safe even after canonical CPU state exists."""

    param = nn.Parameter(torch.zeros(8, device='cuda'))
    optimizer = torch.optim.SGD([param], lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    d2h_stream, h2d_stream = manager.transfer_streams
    manager._cpu_state[param]['moment'] = torch.empty(param.shape, device='cpu', pin_memory=True)

    manager.use_transfer_streams(d2h_stream, h2d_stream)

    with pytest.raises(RuntimeError, match="cannot change after first use"):
        manager.use_transfer_streams(torch.cuda.Stream(), h2d_stream)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_chunked_step_releases_staging_slots_when_optimizer_raises():
    """An optimizer failure must not leave reusable staging buffers owned by the manager."""

    class FailingOptimizer(torch.optim.Optimizer):
        def __init__(self, params):
            super().__init__(params, defaults={})

        def step(self, closure=None):
            raise RuntimeError("optimizer failure")

    param = nn.Parameter(torch.zeros(8, device='cuda'))
    optimizer = FailingOptimizer([param])
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    cpu_state = torch.empty(param.shape, device='cpu', pin_memory=True)
    optimizer.state[param]['moment'] = cpu_state
    manager._cpu_state[param]['moment'] = cpu_state

    with pytest.raises(RuntimeError, match="optimizer failure"):
        manager.step()

    assert all(not slot.buffers for slot in manager.staging_pool.slots)
    manager.synchronize_for_checkpoint()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_state_staging_views_are_aligned_and_non_overlapping():
    """Flat staging pools must preserve a distinct aligned region for every state tensor."""

    params = [nn.Parameter(torch.zeros(size, device="cuda")) for size in (3, 5, 7)]
    optimizer = torch.optim.SGD(params, lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    for param in params:
        cpu_state = torch.empty(param.shape, dtype=torch.float32, device="cpu", pin_memory=True)
        optimizer.state[param]["moment"] = cpu_state
        manager._cpu_state[param]["moment"] = cpu_state

    staging_views = manager._state_staging_views(manager.chunks[0])
    byte_ranges = []
    for _, _, _, gpu_tensor in staging_views:
        start = gpu_tensor.data_ptr()
        assert start % 256 == 0
        byte_ranges.append((start, start + gpu_tensor.numel() * gpu_tensor.element_size()))

    byte_ranges.sort()
    assert all(left[1] <= right[0] for left, right in zip(byte_ranges, byte_ranges[1:]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_mixed_dtype_chunks_reuse_one_staging_buffer_per_slot():
    """FP32 chunks followed by BF16 chunks must not leave the FP32 storage allocated."""

    params = [nn.Parameter(torch.zeros(1024, device="cuda")) for _ in range(4)]
    optimizer = torch.optim.SGD(params, lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    state_dtypes = (
        {"exp_avg": torch.float32, "master_param": torch.float32},
        {"exp_avg": torch.float32, "master_param": torch.float32},
        {"exp_avg": torch.bfloat16, "exp_avg_sq": torch.bfloat16, "master_param": torch.int16},
        {"exp_avg": torch.bfloat16, "exp_avg_sq": torch.bfloat16, "master_param": torch.int16},
    )
    for param, dtypes in zip(params, state_dtypes):
        for key, dtype in dtypes.items():
            cpu_state = torch.empty(param.shape, dtype=dtype, device="cpu", pin_memory=True)
            optimizer.state[param][key] = cpu_state
            manager._cpu_state[param][key] = cpu_state

    fp32_storages = []
    for param in params[:2]:
        staging_views = manager._state_staging_views(OptimizerStateChunk((param,)))
        fp32_storages.append({view.untyped_storage().data_ptr() for *_, view in staging_views})
    for param, fp32_storage in zip(params[2:], fp32_storages):
        staging_views = manager._state_staging_views(OptimizerStateChunk((param,)))
        assert {view.untyped_storage().data_ptr() for *_, view in staging_views} == fp32_storage

    largest_chunk_bytes = 2 * params[0].numel() * 4
    assert all(len(slot.buffers) == 1 for slot in manager.staging_pool.slots)
    staging_bytes = sum(
        buffer.numel() * buffer.element_size()
        for slot in manager.staging_pool.slots
        for buffer in slot.buffers.values()
    )
    assert staging_bytes == 2 * largest_chunk_bytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_state_h2d_waits_for_compute_stream_before_reusing_staging_buffer():
    """H2D must not overwrite compute-stream storage while prior work still uses it."""

    param = nn.Parameter(torch.zeros(4096, device="cuda"))
    optimizer = torch.optim.SGD([param], lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    cpu_state = torch.zeros(param.shape, dtype=torch.float32, device="cpu", pin_memory=True)
    optimizer.state[param]["moment"] = cpu_state
    manager._cpu_state[param]["moment"] = cpu_state

    compute_stream = torch.cuda.Stream()
    with torch.cuda.stream(compute_stream):
        # Allocate the reusable slot on the compute stream, then make its last compute use
        # finish well after the tiny CPU-to-GPU copy would finish without stream ordering.
        staging_views = manager._state_staging_views(manager.chunks[0])
        manager.staging_pool.next_slot = 0
        torch.cuda._sleep(50_000_000)
        staging_views[0][3].fill_(7)
        prefetch = manager._prefetch_state(manager.chunks[0])

    assert prefetch.event is not None
    prefetch.event.synchronize()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        optimizer.state[param]["moment"], torch.zeros_like(optimizer.state[param]["moment"])
    )
    manager.synchronize_for_checkpoint()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_chained_managers_hand_staging_windows_over_while_d2h_drains():
    """A chained manager reuses its predecessor's staging windows without racing its D2H.

    The predecessor's D2H is held back behind a GPU sleep, so the successor starts while that
    copy still reads the predecessor's windows. Freed, those windows would stay unusable until
    the copy finished, and the successor would allocate its own. Handed over through the
    chain's shared pool, the chain stays within one manager's two windows, and the
    successor's H2D into them waits for the predecessor's copy to finish.
    """

    def make_manager(streams=()):
        params = [nn.Parameter(torch.randn(256 * 1024, device="cuda")) for _ in range(4)]
        optimizer = torch.optim.Adam(params, lr=0.1)
        manager = ChunkedOptimizerStateOffloader(
            optimizer=optimizer,
            master_params=[],
            chunk_size_bytes=2 * 1024**2,
            offload_fraction=1.0,
            state_dtypes=(torch.float32, torch.float32),
            **dict(zip(("d2h_stream", "h2d_stream"), streams)),
        )
        reference_params = [nn.Parameter(param.detach().clone()) for param in params]
        reference = torch.optim.Adam(reference_params, lr=0.1)
        return params, optimizer, manager, reference_params, reference

    torch.manual_seed(0)
    first = make_manager()
    second = make_manager(first[2].transfer_streams)
    second[2].use_staging_pool(first[2].staging_pool)
    pool = first[2].staging_pool

    def step_chain(delayed=False):
        for params, _, manager, reference_params, reference in (first, second):
            for index, (param, reference_param) in enumerate(zip(params, reference_params)):
                param.grad = torch.full_like(param, 0.25 * (index + 1))
                reference_param.grad = param.grad.clone()
            reference.step()
        with pool.hold():
            first[2].step()
            first_peak = torch.cuda.memory_stats()["active_bytes.all.peak"] - base
            if delayed:
                assert not first[2]._d2h_stream.query(), "the delayed D2H must still run"
            second[2].step()
        return first_peak

    # The first update creates Adam state lazily, outside the staging windows.
    base = 0
    step_chain()

    schedule_d2h = first[2]._schedule_state_d2h

    def delayed_d2h(params):
        with torch.cuda.stream(first[2]._d2h_stream):
            torch.cuda._sleep(100_000_000)
        schedule_d2h(params)

    first[2]._schedule_state_d2h = delayed_d2h
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_stats()["active_bytes.all.current"]
    torch.cuda.reset_peak_memory_stats()
    first_peak = step_chain(delayed=True)
    chain_peak = torch.cuda.memory_stats()["active_bytes.all.peak"] - base
    assert not pool.in_use
    assert chain_peak <= first_peak, (
        f"successor did not reuse the staging windows: chain peak "
        f"{chain_peak / 1024**2:.1f} MiB, first-manager peak {first_peak / 1024**2:.1f} MiB"
    )

    for _, optimizer, manager, _, _ in (first, second):
        manager.synchronize_for_checkpoint()
    for params, optimizer, _, reference_params, reference in (first, second):
        for param, reference_param in zip(params, reference_params):
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    optimizer.state[param][key],
                    reference.state[reference_param][key].cpu(),
                    msg=key,
                )
            torch.testing.assert_close(param, reference_param)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_master_h2d_allocates_on_compute_stream():
    """A restored master window must return to the compute stream's allocator pool."""

    param = nn.Parameter(torch.ones(4096, device="cuda"))
    optimizer = torch.optim.SGD([param], lr=0.1)
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=[param],
        chunk_size_bytes=0,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    manager.synchronize_for_checkpoint()
    assert param.device.type == "cpu"

    allocation_streams = []
    compute_stream = torch.cuda.Stream()
    empty_like = torch.empty_like

    def record_allocation_stream(*args, **kwargs):
        allocation_streams.append(torch.cuda.current_stream().cuda_stream)
        tensor = empty_like(*args, **kwargs)
        # If master H2D does not wait for this allocation/owner stream, the delayed
        # sentinel write can race after the CPU master copy and remain visible.
        torch.cuda._sleep(50_000_000)
        tensor.fill_(7)
        return tensor

    with (
        torch.cuda.stream(compute_stream),
        mock.patch.object(torch, "empty_like", side_effect=record_allocation_stream),
    ):
        manager.prefetch_master_for_step()

    manager.ensure_master_for_param_sync()
    torch.cuda.synchronize()
    assert allocation_streams == [compute_stream.cuda_stream]
    assert param.is_cuda
    torch.testing.assert_close(param, torch.ones_like(param))
    manager.synchronize_for_checkpoint()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_master_restore_for_param_sync_drains_pending_chunks():
    """A whole-master consumer enqueues the copies the per-chunk prefetch left pending."""

    params, manager, before = _chunked_sgd_manager()

    manager.prefetch_master_for_step()
    assert manager._master_h2d_pending
    manager.ensure_master_for_param_sync()
    torch.cuda.synchronize()

    assert not manager._master_h2d_in_flight()
    assert manager._master_weights_resident
    for param, previous in zip(params, before):
        torch.testing.assert_close(param.detach().cpu(), previous)
    manager.synchronize_for_checkpoint()


def test_pre_forward_gather_excludes_ordinary_distributed_optimizer():
    events = []
    children = [
        SimpleNamespace(
            optimizer_state_offload_requires_pre_forward_param_sync=lambda flag=flag: flag,
            start_param_sync_for_bucket_group_subset=lambda force_sync, name=name: events.append(
                (name, force_sync)
            ),
        )
        for name, flag in (("compact_muon", True), ("adam_distopt", False))
    ]
    chain = object.__new__(ChainedOptimizer)
    chain.chained_optimizers = children
    chain.start_param_sync_for_bucket_group_subset(force_sync=True)
    assert events == [("compact_muon", True)]


@pytest.mark.parametrize(
    "options,match",
    [
        ({"optimizer_cuda_graph": True}, "optimizer CUDA graphs"),
        ({"second_order_optimizer_grad_collective": "reduce-scatter"}, "compact"),
        ({"optimizer_state_offload_fraction": -0.1}, "fraction"),
        ({"optimizer_state_offload_chunk_size_mb": -1}, "non-negative"),
    ],
)
def test_invalid_muon_offload_config_rejected(options, match):
    kwargs = dict(
        optimizer="muon",
        bf16=True,
        use_distributed_optimizer=True,
        second_order_optimizer_grad_collective="all-reduce",
        chunked_optimizer_state_offload=True,
    )
    kwargs.update(options)
    with pytest.raises((AssertionError, ValueError), match=match):
        OptimizerConfig(**kwargs).validate()


def test_offload_default_and_zero_fraction_keep_existing_behavior():
    assert not OptimizerConfig().chunked_optimizer_state_offload
    OptimizerConfig(
        optimizer="muon",
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_fraction=0.0,
        optimizer_cuda_graph=True,
    ).validate()


def test_direct_step_restores_master_without_finalization_hook():
    events = []
    opt = object.__new__(Float16OptimizerWithFloat16Params)
    opt.config = SimpleNamespace(timers=None)
    opt._optimizer_state_offloader = SimpleNamespace(
        prefetch_master_for_step=lambda: events.append("restore")
    )
    opt._defer_optimizer_state_prefetch_to_step = True
    opt.is_stub_optimizer = False
    opt.grad_scaler = None
    opt._copy_model_grads_to_main_grads = lambda: events.append("copy_grad")
    assert not opt.prepare_grads()
    assert events == ["restore", "copy_grad"]


@pytest.mark.parametrize(
    "runtime,match",
    [
        ({"use_megatron_fsdp": True}, "Megatron-FSDP"),
        ({"saves_optimizer": True, "ckpt_format": "torch"}, "torch_dist"),
        ({"saves_optimizer": True, "ckpt_format": "torch_dist", "async_save": True}, "async"),
    ],
)
def test_typed_config_rejects_unsupported_offload_runtime(runtime, match):
    config = OptimizerConfig(chunked_optimizer_state_offload=True)
    with pytest.raises(ValueError, match=match):
        config.validate_state_offload_runtime(**runtime)
    config.optimizer_state_offload_fraction = 0.0
    config.validate_state_offload_runtime(**runtime)


def test_typed_config_allows_full_iteration_cuda_graph_and_rejects_optimizer_cuda_graph():
    config = OptimizerConfig(chunked_optimizer_state_offload=True)
    config.validate_state_offload_runtime(cuda_graph_impl="full_iteration")
    opt_cg_config = OptimizerConfig(
        chunked_optimizer_state_offload=True, optimizer_cuda_graph=True
    )
    with pytest.raises(ValueError, match="optimizer CUDA graphs"):
        opt_cg_config.validate_state_offload_runtime(cuda_graph_impl="full_iteration")


def test_standard_chained_optimizer_shares_state_offload_streams():
    """Ordinary chained Adam-style siblings share transfer ordering, not only LayerWise."""

    class FakeManager:
        def __init__(self):
            self.transfer_streams = (object(), object())
            self.staging_pool = object()

        def use_transfer_streams(self, d2h_stream, h2d_stream):
            self.transfer_streams = (d2h_stream, h2d_stream)

        def use_staging_pool(self, pool):
            self.staging_pool = pool

    class FakeOptimizer:
        def __init__(self, config, manager):
            self.config = config
            self._optimizer_state_offloader = manager
            self._defer_optimizer_master_offload_for_param_sync = False

        def set_optimizer_state_offload_deferred_lifecycle(self, **lifecycle):
            pass

    config = object()
    managers = [FakeManager(), FakeManager()]
    ChainedOptimizer([FakeOptimizer(config, manager) for manager in managers])

    assert managers[1].transfer_streams[0] is managers[0].transfer_streams[0]
    assert managers[1].transfer_streams[1] is managers[0].transfer_streams[1]
    assert managers[1].staging_pool is managers[0].staging_pool


@pytest.mark.parametrize(
    "fp8,overlap,expected", [(True, True, True), (False, True, False), (True, False, False)]
)
def test_layerwise_empty_owner_joins_same_pre_forward_gather(fp8, overlap, expected):
    from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer

    config = OptimizerConfig(optimizer="muon", chunked_optimizer_state_offload=True)
    policy = SimpleNamespace(fp8_param_gather=fp8, overlap_param_gather=overlap)
    flags = []
    calls = []
    for owner_count in (1, 0):
        optimizer = object.__new__(LayerWiseDistributedOptimizer)
        optimizer.chained_optimizers = [object()] * owner_count
        optimizer._configure_optimizer_state_offload_sync(config, policy)
        flags.append(optimizer.optimizer_state_offload_requires_pre_forward_param_sync())
        bucket = SimpleNamespace(
            params_list=[SimpleNamespace(is_managed_by_layer_wise_optimizer=True)]
        )
        group = SimpleNamespace(buckets=[bucket])
        optimizer.model_chunks = [
            SimpleNamespace(
                bucket_groups=[group],
                expert_parallel_bucket_groups=[],
                _start_bucket_group_param_sync=lambda group, force_sync: calls.append(force_sync),
            )
        ]
        if flags[-1]:
            optimizer.start_param_sync_for_bucket_group_subset(force_sync=True)
            assert group.param_gather_pinned_before_master_offload
    assert flags == [expected, expected]
    assert calls == ([True, True] if expected else [])


def _chunked_sgd_manager():
    """Four one-parameter chunks of SGD-with-momentum state, offloaded to the CPU."""

    params = [nn.Parameter(torch.full((4096,), float(i + 1), device="cuda")) for i in range(4)]
    optimizer = torch.optim.SGD(params, lr=0.1, momentum=0.9)
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()  # materialize the momentum buffers so the state is chunkable
    manager = ChunkedOptimizerStateOffloader(
        optimizer=optimizer,
        master_params=params,
        chunk_size_bytes=4096 * torch.float32.itemsize,
        offload_fraction=1.0,
        state_dtypes=(torch.float32,),
    )
    assert len(manager.chunks) == 4
    manager.synchronize_for_checkpoint()
    assert all(param.device.type == "cpu" for param in params)
    return params, manager, [param.detach().clone() for param in params]


def test_hybrid_buckets_preserve_scalar_expert_communication_domain():
    from megatron.core.optimizer import _bucket_emerging_param_groups

    groups = [
        dict(optimizer=name, is_expert_parallel=expert, is_expert=expert, params=[])
        for name in ("muon", "adam")
        for expert in (False, True)
    ]
    buckets = _bucket_emerging_param_groups(groups, "muon", True, True)
    assert set(buckets) == {
        ("muon", False, False),
        ("muon", False, True),
        ("adam", False, False),
        ("adam", True, False),
    }
