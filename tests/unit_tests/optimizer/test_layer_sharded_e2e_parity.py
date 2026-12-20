# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""End-to-end parity for layer-sharded Muon through the real training-loop path.

Runs ``setup_model_and_optimizer`` on a TP(2) x GTP_remat(2) grid and checks that the
loss trajectory of ``--muon-tp-mode layer_sharded`` (the two-stage exchange over a
genuine GTP_remat x TP domain) is bitwise identical to ``duplicated`` mode.

Skips at module level when GTP is unavailable (TransformerEngine < 2.19.0.dev0), like
``test_gtp_fp8_param_gather.py``.

The hybrid test runs ``--muon-expert-tp-mode`` on the MoE grid: each weight family gets the
base optimizer its mode selects, with losses bitwise those of all-duplicated.

Launch with 4 ranks:
  torchrun --nproc-per-node=4 -m pytest tests/unit_tests/optimizer/test_layer_sharded_e2e_parity.py
"""

import pytest
import torch

pytest.importorskip("emerging_optimizers", reason="LayerShardedMuon requires emerging-optimizers")

from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

if not HAVE_GTP:
    pytest.skip("GTP requires TransformerEngine >= 2.19", allow_module_level=True)

from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon
from megatron.core.optimizer.layer_sharded_muon import LayerShardedMuon
from tests.unit_tests.test_fp8_param import TestFP8Param as _Harness
from tests.unit_tests.test_utilities import Utils

# Plain bf16 run: the harness defaults to FP8, which is orthogonal here. ``fp8=None`` turns
# it off; the harness's positional ``recipe`` must then not be "mxfp8", because validate_args
# ties GTP + mxfp8 to --fp8-param-gather.
_RECIPE = "tensorwise"
_COMMON = dict(
    fp8=None,
    num_steps=8,
    num_layers=2,
    padded_vocab_size=512,
    hidden_size=256,
    num_attention_heads=8,
    ffn_hidden_size=512,
    global_batch_size=2,
    optimizer="muon",
    muon_scalar_optimizer="adam",
    muon_momentum=0.9,
    muon_scale_mode="spectral",
    muon_num_ns_steps=5,
    muon_coefficient_type="quintic",
    muon_split_qkv=False,
    lr=1e-3,
    clip_grad=0.0,
    hidden_dropout=0.0,
    attention_dropout=0.0,
    # 4 shards per weight over TP 2 => GTP_remat 2: a genuinely 2-D (GTP_remat x TP) domain.
    tensor_parallel_num_weight_shards=4,
    untie_embeddings_and_output_weights=True,
    overlap_param_gather=False,
    overlap_grad_reduce=False,
)

_MOE = dict(
    num_experts=2,
    moe_grouped_gemm=True,
    moe_single_grouped_weight=False,
    moe_ffn_hidden_size=512,
    expert_model_parallel_size=1,
    expert_tensor_parallel_size=2,
    expert_tensor_parallel_num_weight_shards=4,
    moe_token_dispatcher_type="alltoall",
    moe_router_topk=1,
    moe_router_pre_softmax=True,
    moe_router_load_balancing_type="none",
    moe_aux_loss_coeff=0.0,
    add_bias_linear=False,
)


class _LayerShardedHarness(_Harness):
    """Records, right after construction, which optimizer instances and exchange paths exist."""

    def _on_model_built(self, model_chunks, optimizer, args):
        found = []
        self.offload_managers = []
        self.pre_forward_sync_required = (
            optimizer.optimizer_state_offload_requires_pre_forward_param_sync()
        )

        def visit(opt):
            if isinstance(opt, LayerShardedMuon):
                found.append(opt)
                return
            children = getattr(opt, 'chained_optimizers', None)
            if children:
                # ChainedOptimizer (incl. LayerWiseDistributedOptimizer): its ``optimizer``
                # property asserts a single child, so recurse into the children instead.
                for child in children:
                    visit(child)
                return
            # Float16OptimizerWithFloat16Params / FP32Optimizer store the base optimizer as
            # a plain attribute; vars() avoids triggering any property.
            inner = vars(opt).get('optimizer')
            manager = vars(opt).get('_optimizer_state_offloader')
            if isinstance(inner, TensorParallelMuon) and manager is not None:
                self.offload_managers.append((inner, manager))
            if inner is not None and inner is not opt:
                visit(inner)

        visit(optimizer)
        wired = [pgs for o in found for pgs in o._group_process_groups.values()]
        self.layer_sharded_instances = len(found)
        self.wired_groups = len(wired)
        # A domain is 2-D only when both axis groups are non-trivial.
        self.two_d_groups = sum(
            1
            for pgs in wired
            if pgs[0] is not None and pgs[0].size() > 1 and pgs[1] is not None and pgs[1].size() > 1
        )


class _HybridHarness(_LayerShardedHarness):
    """Also records, for every Muon base optimizer, its class and which weight family
    (``expert_tp``, copied onto the main params) its params belong to."""

    def _on_model_built(self, model_chunks, optimizer, args):
        super()._on_model_built(model_chunks, optimizer, args)
        families = []

        def visit(opt):
            if isinstance(opt, TensorParallelMuon):
                flags = frozenset(
                    bool(getattr(p, 'expert_tp', False))
                    for group in opt.param_groups
                    for p in group['params']
                )
                families.append((type(opt), flags))
                return
            children = getattr(opt, 'chained_optimizers', None)
            if children:
                for child in children:
                    visit(child)
                return
            inner = vars(opt).get('optimizer')
            if inner is not None and inner is not opt:
                visit(inner)

        visit(optimizer)
        self.muon_families = families


def _assert_bitwise_across_ranks(loss_ref, loss_test, label):
    local = torch.stack((loss_ref, loss_test)).cuda()
    gathered = [torch.empty_like(local) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, local)
    for rank, pair in enumerate(gathered):
        finite = bool(torch.isfinite(pair).all())
        assert finite, f"{label}: non-finite loss on rank {rank}: {pair.tolist()}"
        max_diff = (pair[0] - pair[1]).abs().max().item()
        assert torch.equal(pair[0], pair[1]), (
            f"{label}: rank {rank} diverges, max |diff|={max_diff:.3e}\n"
            f"  duplicated   : {pair[0].tolist()}\n  layer_sharded: {pair[1].tolist()}"
        )


def _run_pair(extra, label):
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for TP2 x GTP2")
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    try:
        common = {**_COMMON, **extra}
        loss_dup = harness._run_test_helper(
            tp_size=2, recipe=_RECIPE, fp8_param_gather=False, muon_tp_mode="duplicated", **common
        )
        assert harness.layer_sharded_instances == 0
        loss_lsh = harness._run_test_helper(
            tp_size=2,
            recipe=_RECIPE,
            fp8_param_gather=False,
            muon_tp_mode="layer_sharded",
            **common,
        )
        assert harness.layer_sharded_instances >= 1, "no LayerShardedMuon was constructed"
        assert harness.wired_groups > 0, "the layer-wise wiring assigned no NS homes"
        assert harness.two_d_groups == harness.wired_groups, (
            f"only {harness.two_d_groups} of {harness.wired_groups} wired groups span a 2-D "
            "(GTP_remat x TP) domain; the test grid is not what it claims"
        )
        _assert_bitwise_across_ranks(loss_dup, loss_lsh, label)
        if torch.distributed.get_rank() == 0:
            print(
                f"[{label}] {len(loss_dup)} steps bitwise identical; LayerShardedMuon "
                f"instances={harness.layer_sharded_instances}, two-stage groups="
                f"{harness.wired_groups}, losses={loss_lsh.tolist()}"
            )
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


@pytest.mark.launch_on_gb200
def test_dense_layer_sharded_matches_duplicated_end_to_end():
    """Dense GPT, TP2 x GTP2: layer_sharded (two-stage) through the training loop ==
    duplicated, bitwise."""
    _run_pair({}, "dense")


@pytest.mark.launch_on_gb200
def test_moe_layer_sharded_matches_duplicated_end_to_end():
    """GPT-MoE (EP1, ETP2 x EGTP2): layer_sharded (two-stage) == duplicated, bitwise."""
    _run_pair(_MOE, "moe")


def _muon_class(mode):
    return LayerShardedMuon if mode == "layer_sharded" else TensorParallelMuon


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize(
    "dense_mode, expert_mode", [("duplicated", "layer_sharded"), ("layer_sharded", "duplicated")]
)
def test_moe_hybrid_modes_match_duplicated_end_to_end(dense_mode, expert_mode):
    """GPT-MoE (EP1, ETP2 x EGTP2) with --muon-expert-tp-mode through the training loop.

    Covers the seam the unit tests do not: config -> param grouping -> buckets -> one base
    Muon optimizer per weight family -> step. EP=1 with matching dense/expert TP and GTP sizes
    gives the routed experts ``allreduce=True``, so the split must follow the semantic expert
    marker, not the communication flag. layer_sharded is bitwise duplicated, so every loss
    must equal the all-duplicated run's."""
    if Utils.world_size != 4:
        pytest.skip("Requires exactly 4 torchrun ranks for TP2 x GTP2")
    label = f"moe hybrid dense={dense_mode} expert={expert_mode}"
    harness = _HybridHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    try:
        common = {**_COMMON, **_MOE}
        loss_dup = harness._run_test_helper(
            tp_size=2, recipe=_RECIPE, fp8_param_gather=False, muon_tp_mode="duplicated", **common
        )
        loss_hybrid = harness._run_test_helper(
            tp_size=2,
            recipe=_RECIPE,
            fp8_param_gather=False,
            muon_tp_mode=dense_mode,
            muon_expert_tp_mode=expert_mode,
            **common,
        )
        expected = {
            (_muon_class(dense_mode), frozenset({False})),
            (_muon_class(expert_mode), frozenset({True})),
        }
        got = set(harness.muon_families)
        assert got == expected, (
            f"{label}: each weight family must get its own base optimizer of the class its "
            f"mode selects; got {got}, expected {expected}"
        )
        _assert_bitwise_across_ranks(loss_dup, loss_hybrid, label)
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


def _assert_pinned_host_state(managers):
    for _, manager in managers:
        manager.synchronize_for_checkpoint()
        tensors = [tensor for state in manager._cpu_state.values() for tensor in state.values()]
        tensors.extend(manager._cpu_master.values())
        assert tensors, "Each exercised Muon manager must have canonical host state"
        assert all(tensor.device.type == 'cpu' and tensor.is_pinned() for tensor in tensors)


def _assert_offload_fraction(managers, fraction):
    """Each group reaches its byte target with at most one partially budgeted bundle."""
    for inner, manager in managers:
        assert manager.offload_fraction == fraction
        assert set(manager._cpu_state) == set(manager.selected_params)
        for group in inner.param_groups:
            params = set(group["params"])
            if not params:
                continue
            selected = [p for p in manager.selected_params if p in params]
            assert selected
            if fraction == 1.0:
                assert set(selected) == params
                continue
            total = sum(manager._estimated_bundle_bytes(p) for p in params)
            sizes = [manager._estimated_bundle_bytes(p) for p in selected]
            used = sum(sizes)
            assert used - sizes[-1] < total * fraction <= used


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('fraction', [0.5, 1.0])
@pytest.mark.parametrize("grid", ["dense-tp2", "moe-etp2", "moe-ep2", "hybrid-gtp4", "hybrid-ep2"])
def test_muon_chunked_offload_end_to_end(grid, fraction):
    """Resident and offloaded production GPT updates match on dense/expert GTP grids."""
    if Utils.world_size != 4:
        pytest.skip('Requires exactly four ranks')
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    common = dict(
        _COMMON,
        hidden_size=512,
        ffn_hidden_size=1024,
        muon_tp_mode='layer_sharded',
        layer_wise_param_layout='compact',
        ckpt_format='torch_dist',
        async_save=False,
    )
    tp = 2
    if grid != 'dense-tp2':
        common.update(_MOE, moe_ffn_hidden_size=1024)
    hybrid = grid.startswith("hybrid-")
    if hybrid or grid == "moe-ep2":
        tp = 1
        common.update(expert_tensor_parallel_size=1, global_batch_size=4)
    if hybrid:
        common.update(
            muon_tp_mode='auto',
            muon_expert_tp_mode='layer_sharded',
            muon_split_qkv=True,
            muon_split_qkv_per_head=True,
        )
    if grid.endswith("-ep2"):
        common.update(expert_model_parallel_size=2, expert_tensor_parallel_num_weight_shards=2)
    try:
        reference = harness._run_test_helper(tp, _RECIPE, fp8_param_gather=False, **common)
        assert not harness.offload_managers
        actual = harness._run_test_helper(
            tp,
            _RECIPE,
            fp8_param_gather=False,
            **common,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_chunk_size_mb=1,
            optimizer_state_offload_fraction=fraction,
        )
        _assert_pinned_host_state(harness.offload_managers)
        _assert_offload_fraction(harness.offload_managers, fraction)
        assert len(harness.offload_managers) == (2 if hybrid else 1)
        if grid == "moe-ep2":
            inner, _ = harness.offload_managers[0]
            assert {g["is_expert_parallel"] for g in inner.param_groups if g["params"]} == {
                False,
                True,
            }
        assert all(len(manager.chunks) > 1 for _, manager in harness.offload_managers)
        assert len({id(manager.staging_pool) for _, manager in harness.offload_managers}) == 1
        assert all(
            inner._rebalance_homes_per_call
            for inner, _ in harness.offload_managers
            if isinstance(inner, LayerShardedMuon)
        )
        _assert_bitwise_across_ranks(reference, actual, f'{grid} offload {fraction}')
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('source_offload', [False, True])
def test_hybrid_muon_checkpoint_resume_end_to_end(tmp_path_dist_ckpt, source_offload):
    """A trained hybrid GTP checkpoint resumes bitwise with offload disabled or enabled."""
    from megatron.core.dist_checkpointing import load, save
    from megatron.core.utils import unwrap_model
    from megatron.training.training import force_param_sync
    from tests.unit_tests.dist_checkpointing import TempNamedDir
    from tests.unit_tests.dist_checkpointing.test_layer_wise_optimizer import (
        check_equal,
        clone_to_cpu,
    )

    if Utils.world_size != 4:
        pytest.skip('Requires exactly four ranks')
    metadata = {'distrib_optim_sharding_type': 'dp_reshardable'}

    class CheckpointHarness(_LayerShardedHarness):
        restore_from = None

        def _on_model_built(self, model_chunks, optimizer, args):
            super()._on_model_built(model_chunks, optimizer, args)
            self.current_model, self.current_optimizer = unwrap_model(model_chunks)[0], optimizer
            if self.restore_from is None:
                return
            model_sd = self.current_model.sharded_state_dict()
            optimizer_sd = optimizer.sharded_state_dict(
                model_sd, is_loading=True, metadata=metadata
            )
            restored = load({'model': model_sd, 'optimizer': optimizer_sd}, self.restore_from)
            self.current_model.load_state_dict(restored['model'])
            optimizer.load_state_dict(restored['optimizer'])
            force_param_sync(model_chunks, optimizer=optimizer)
            optimizer.synchronize_optimizer_state_for_checkpoint()
            check_equal(
                self.expected_model_parameters,
                clone_to_cpu(dict(self.current_model.named_parameters())),
            )
            check_equal(self.expected_optimizer_state, clone_to_cpu(optimizer.state_dict()))

    harness = CheckpointHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    common = {
        **_COMMON,
        **_MOE,
        'hidden_size': 512,
        'ffn_hidden_size': 1024,
        'moe_ffn_hidden_size': 1024,
        'expert_tensor_parallel_size': 1,
        'global_batch_size': 4,
        'muon_tp_mode': 'auto',
        'muon_expert_tp_mode': 'layer_sharded',
        'muon_split_qkv': True,
        'muon_split_qkv_per_head': True,
        'layer_wise_param_layout': 'compact',
        'ckpt_format': 'torch_dist',
        'async_save': False,
        'optimizer_state_offload_chunk_size_mb': 1,
    }
    try:
        harness._run_test_helper(
            1,
            _RECIPE,
            fp8_param_gather=False,
            **common,
            chunked_optimizer_state_offload=source_offload,
        )
        harness.current_optimizer.synchronize_optimizer_state_for_checkpoint()
        harness.expected_model_parameters = clone_to_cpu(
            dict(harness.current_model.named_parameters())
        )
        harness.expected_optimizer_state = clone_to_cpu(harness.current_optimizer.state_dict())
        with TempNamedDir(
            tmp_path_dist_ckpt / f'hybrid_offload_{source_offload}', sync=True
        ) as ckpt:
            model_sd = harness.current_model.sharded_state_dict()
            optimizer_sd = harness.current_optimizer.sharded_state_dict(model_sd, metadata=metadata)
            save({'model': model_sd, 'optimizer': optimizer_sd}, ckpt)
            harness.restore_from = ckpt
            reference = harness._run_test_helper(
                1, _RECIPE, fp8_param_gather=False, **common, chunked_optimizer_state_offload=False
            )
            harness.current_optimizer.synchronize_optimizer_state_for_checkpoint()
            reference_state = clone_to_cpu(harness.current_optimizer.state_dict())
            reference_model = clone_to_cpu(dict(harness.current_model.named_parameters()))
            actual = harness._run_test_helper(
                1, _RECIPE, fp8_param_gather=False, **common, chunked_optimizer_state_offload=True
            )
            harness.current_optimizer.synchronize_optimizer_state_for_checkpoint()
            _assert_pinned_host_state(harness.offload_managers)
            assert len(harness.offload_managers) == 2
            _assert_bitwise_across_ranks(
                reference, actual, f'hybrid checkpoint source={source_offload}'
            )
            check_equal(reference_state, clone_to_cpu(harness.current_optimizer.state_dict()))
            check_equal(
                reference_model, clone_to_cpu(dict(harness.current_model.named_parameters()))
            )
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)


@pytest.mark.launch_on_gb200
@pytest.mark.parametrize('overlap', [False, True])
def test_hybrid_muon_fp8_gather_with_offload(overlap):
    """Native MXFP8 gathers finish before both Muon children offload their masters."""
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip('Native GTP MXFP8 parameter gather requires Blackwell or newer')
    if Utils.world_size != 4:
        pytest.skip('Requires exactly four ranks')
    harness = _LayerShardedHarness()
    harness.setup_method(None)
    harness.seq_length = 64
    harness.micro_batch_size = 1
    common = {
        **_COMMON,
        **_MOE,
        'hidden_size': 512,
        'ffn_hidden_size': 1024,
        'moe_ffn_hidden_size': 1024,
        'fp8': 'e4m3',
        'expert_model_parallel_size': 2,
        'expert_tensor_parallel_size': 1,
        'expert_tensor_parallel_num_weight_shards': 2,
        'global_batch_size': 4,
        'muon_tp_mode': 'auto',
        'muon_expert_tp_mode': 'layer_sharded',
        'muon_split_qkv': True,
        'muon_split_qkv_per_head': True,
        'layer_wise_param_layout': 'compact',
        'ckpt_format': 'torch_dist',
        'async_save': False,
        'overlap_param_gather': overlap,
        'overlap_grad_reduce': overlap,
    }
    try:
        reference = harness._run_test_helper(1, 'mxfp8', fp8_param_gather=True, **common)
        actual = harness._run_test_helper(
            1,
            'mxfp8',
            fp8_param_gather=True,
            **common,
            chunked_optimizer_state_offload=True,
            optimizer_state_offload_chunk_size_mb=1,
        )
        assert len(harness.offload_managers) == 2
        _assert_pinned_host_state(harness.offload_managers)
        assert harness.pre_forward_sync_required == overlap
        _assert_bitwise_across_ranks(reference, actual, f'FP8 hybrid offload overlap={overlap}')
    finally:
        harness.teardown_method(None)
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import update_gtp_config

        update_gtp_config(pad_for_alignment=16, calculate_per_token_loss=False)
