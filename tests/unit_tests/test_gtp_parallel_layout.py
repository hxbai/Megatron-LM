# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# GTP packing policy regressions independently implemented from:
# Source: https://github.com/yuzhongw-nvidia/Megatron-LM
# Revision: d68afdc445f0d313ba815ab6aed4c822e8da3fe6; license: BSD-3-Clause.

"""Tests for GTP weight and token layouts."""

import itertools
from fractions import Fraction
from types import SimpleNamespace

import pytest
import torch

from megatron.core.datasets.data_schedule import DpBalancedScheduler
from megatron.core.datasets.data_schedule_utils import build_packed_microbatches
from megatron.core.model_parallel_config import ModelParallelConfig
from megatron.core.tensor_parallel.gtp_parallel_layout import (
    GTPParallelLayout,
    get_batch_parallel_size,
    resolve_tensor_parallel_sequence_shards,
)


def _by_rank(groups):
    return {rank: group for group in groups for rank in group}


class TestGTPParallelLayout:
    def test_target_nvlink_placement(self):
        for tp in (1, 2):
            _, num_sequence_shards = resolve_tensor_parallel_sequence_shards(
                tp, 64, 64 // tp, tp > 1
            )
            layout = GTPParallelLayout(128, tp, 1, 2, 64 // tp, num_sequence_shards)
            assert layout.batch_parallel_size == 1
            assert layout.dp == 1
            assert layout.num_weight_replicas == 2
            for group in layout.weights.get_ranks("tp-gtp_remat"):
                assert len(group) == 64
                assert len({rank // 64 for rank in group}) == 1
            assert all(len(g) == 128 // tp for g in layout.data.get_ranks("cp"))

    def test_complete_orthogonal_contribution_domains(self):
        # GTP sequence and sample partitions can both vary independently of CP.
        for tp, pp, cp, num_sequence_shards, extra_data, dp in itertools.product(
            (1, 2), (1, 2), (1, 2, 3), (1, 2, 4), (1, 2, 3), (1, 2)
        ):
            weight = num_sequence_shards * extra_data
            world = tp * pp * cp * weight * dp
            layout = GTPParallelLayout(
                world, tp, pp, cp, weight, num_sequence_shards, rank_offset=7
            )
            weights = _by_rank(layout.weights.get_ranks("gtp_remat"))
            replicas = _by_rank(layout.weights.get_ranks("dp"))
            contexts = _by_rank(layout.data.get_ranks("cp"))
            samples = _by_rank(layout.data.get_ranks("gtp_remat-dp"))
            tokens = _by_rank(layout.data.get_ranks("cp-gtp_remat-dp"))
            for rank in range(7, 7 + world):
                assert set(weights[rank]) & set(replicas[rank]) == {rank}
                assert set(contexts[rank]) & set(samples[rank]) == {rank}
                assert len(contexts[rank]) == cp * num_sequence_shards
                assert len(weights[rank]) == weight
                contributions = [peer for r in replicas[rank] for peer in weights[r]]
                assert len(contributions) == len(set(contributions))
                assert set(contributions) == set(tokens[rank])
                # Replica peers own the same shard; CP peers process the same sequence.
                assert len({weights[r].index(r) for r in replicas[rank]}) == 1
                assert len({samples[r].index(r) for r in contexts[rank]}) == 1

    def test_cp_extension_preserves_weight_and_optimizer_ownership(self):
        for tp in (1, 2):
            layouts = [
                GTPParallelLayout(256, tp, 1, cp, 64 // tp, num_sequence_shards)
                for cp in (1, 2, 4)
                for num_sequence_shards in (2, 8, 32)
            ]
            for layout in layouts[1:]:
                for group in ("gtp_remat", "dp", "tp-gtp_remat-pp"):
                    assert layouts[0].weights.get_ranks(group) == layout.weights.get_ranks(group)

    def test_gradient_reductions_count_each_contribution_once(self):
        for cp, num_sequence_shards, weight in ((2, 4, 4), (2, 2, 4), (3, 1, 4), (1, 1, 4)):
            world = cp * weight * 2
            layout = GTPParallelLayout(world, 1, 1, cp, weight, num_sequence_shards)
            weights = _by_rank(layout.weights.get_ranks("gtp_remat"))
            replicas = _by_rank(layout.weights.get_ranks("dp"))
            # Rank-distinct values detect accidentally reduced unrelated shards.
            gradients = [
                [Fraction((r + 1) * (s + 3), 7) for s in range(weight)] for r in range(world)
            ]
            for per_token in (False, True):
                w_div = 1 if per_token else weight
                r_div = 1 if per_token else layout.num_weight_replicas
                token_div = sum(range(1, world + 1)) if per_token else 1
                for rank in range(world):
                    shard = weights[rank].index(rank)
                    matrix_grad = (
                        sum(
                            sum(gradients[p][shard] for p in weights[r]) / w_div
                            for r in replicas[rank]
                        )
                        / r_div
                        / token_div
                    )
                    # Norm/bias: DDP across replicas followed by GTP all-reduce.
                    replicated_grad = (
                        sum(
                            sum(gradients[p][0] for p in replicas[r]) / r_div for r in weights[rank]
                        )
                        / w_div
                        / token_div
                    )
                    divisor = token_div if per_token else world
                    assert matrix_grad == sum(g[shard] for g in gradients) / divisor
                    assert replicated_grad == sum(g[0] for g in gradients) / divisor

    def test_sample_accounting(self):
        legacy = SimpleNamespace(data_parallel_size=2, gtp_weight_remat_size=4)
        assert get_batch_parallel_size(legacy) == 8
        overlap = SimpleNamespace(
            data_parallel_size=1, gtp_weight_remat_size=32, gtp_remat_num_sequence_shards=32
        )
        assert get_batch_parallel_size(overlap) == 1
        overlap.batch_parallel_size = 3
        assert get_batch_parallel_size(overlap) == 3

    @pytest.mark.parametrize(
        "tp,sp,shards,num_sequence_shards",
        [(1, False, 64, 64), (2, True, 64, 32), (2, True, 16, 8)],
    )
    def test_sequence_shards_include_sp(self, tp, sp, shards, num_sequence_shards):
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            sequence_parallel=sp,
            tensor_parallel_num_weight_shards=64,
            tensor_parallel_num_sequence_shards=shards,
            context_parallel_size=2 * num_sequence_shards,
        )
        assert config.gtp_remat_num_sequence_shards == num_sequence_shards
        layout = GTPParallelLayout(128, tp, 1, 2, 64 // tp, num_sequence_shards)
        assert layout.dp == 1
        assert layout.batch_parallel_size == (64 // tp) // num_sequence_shards

    @pytest.mark.parametrize("tp,sp", [(1, False), (2, False), (2, True)])
    def test_default_has_one_gtp_sequence_shard(self, tp, sp):
        shards, num_sequence_shards = resolve_tensor_parallel_sequence_shards(tp, None, 4, sp)
        assert shards == (tp if sp else 1)
        assert num_sequence_shards == 1
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            sequence_parallel=sp,
            tensor_parallel_num_weight_shards=4 * tp,
            context_parallel_size=2,
        )
        assert config.gtp_remat_num_sequence_shards == 1
        assert config.context_parallel_size == 2

    @pytest.mark.parametrize(
        "tp,pp,cp,weight,sequence_shards,dp",
        [(1, 1, 1, 4, 2, 2), (1, 1, 2, 2, 2, 2), (2, 2, 2, 2, 2, 1)],
    )
    def test_packed_sequence_shards_preserve_cp_samples_and_metadata(
        self, tp, pp, cp, weight, sequence_shards, dp
    ):
        """Supported layouts must pack the same documents on every actual CP peer."""
        config = ModelParallelConfig(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            pipeline_dtype=torch.bfloat16,
            sequence_parallel=tp > 1,
            tensor_parallel_num_weight_shards=tp * weight,
            tensor_parallel_num_sequence_shards=tp * sequence_shards,
            context_parallel_size=cp * sequence_shards,
            sequence_packing_scheduler="dp_balanced",
            max_seqlen_per_dp_cp_rank=16,
        )
        layout = GTPParallelLayout(tp * pp * cp * weight * dp, tp, pp, cp, weight, sequence_shards)
        contexts = _by_rank(layout.data.get_ranks("cp"))
        owners = _by_rank(layout.data.get_ranks("gtp_remat-dp"))
        runtime_cp = config.context_parallel_size
        scheduler = DpBalancedScheduler(16, runtime_cp, layout.batch_parallel_size, None)

        # Each three-document pack exactly fills the CP-wide capacity. Two steps
        # and distinct token IDs expose dropped, duplicated or cross-owner packs.
        lengths = [4 * runtime_cp, 4 * runtime_cp, 8 * runtime_cp]
        samples = {
            sample_id: {
                "tokens": torch.full((length,), sample_id, dtype=torch.int64),
                "original_seq_len": torch.tensor(length - 1, dtype=torch.int32),
                "padded_seq_len": torch.tensor(length, dtype=torch.int32),
            }
            for sample_id, length in enumerate(lengths * (2 * layout.batch_parallel_size))
        }
        schedule = scheduler.get_groups_and_subsamples(
            [(sample_id, sample["tokens"].numel()) for sample_id, sample in samples.items()]
        )
        assert len(schedule) == 2

        for token_ranks in layout.data.get_ranks("cp-gtp_remat-dp"):
            observed = []
            packed = {}
            for token_rank, rank in enumerate(token_ranks):
                owner = owners[rank].index(rank)
                for step, assignments in enumerate(schedule):
                    first_sample = 3 * (step * layout.batch_parallel_size + owner)
                    expected_ids = list(range(first_sample, first_sample + 3))
                    assert assignments[token_rank] == expected_ids
                    if contexts[rank].index(rank) == 0:
                        observed.extend(assignments[token_rank])
                packed[rank] = build_packed_microbatches(
                    samples, schedule, token_rank, torch.device("cpu")
                )

            assert sorted(observed) == list(samples)
            for rank in token_ranks:
                peer = contexts[rank][0]
                for actual, expected in zip(packed[rank], packed[peer]):
                    torch.testing.assert_close(actual["tokens"], expected["tokens"])
                    assert actual["cu_seqlens_padded"].tolist() == [
                        0,
                        4 * runtime_cp,
                        8 * runtime_cp,
                        16 * runtime_cp,
                    ]
                    assert actual["cu_seqlens"].tolist() == [
                        0,
                        4 * runtime_cp - 1,
                        8 * runtime_cp - 2,
                        16 * runtime_cp - 3,
                    ]
                    torch.testing.assert_close(actual["max_seqlen"], expected["max_seqlen"])

    def test_packed_sequence_shards_reject_noncontiguous_cp_peers(self):
        with pytest.raises(ValueError, match="contiguous CP"):
            ModelParallelConfig(
                tensor_parallel_num_weight_shards=4,
                tensor_parallel_num_sequence_shards=2,
                context_parallel_size=4,
                sequence_packing_scheduler="dp_balanced",
                max_seqlen_per_dp_cp_rank=16,
            )

    @pytest.mark.parametrize(
        "scheduler,dynamic_cp", [("default_dynamic_cp", True), ("unsupported", False)]
    )
    def test_packed_sequence_shards_require_static_dp_balanced(self, scheduler, dynamic_cp):
        with pytest.raises(ValueError, match="GTP sequence sharding.*dp_balanced"):
            ModelParallelConfig(
                tensor_parallel_num_weight_shards=2,
                tensor_parallel_num_sequence_shards=2,
                context_parallel_size=2,
                sequence_packing_scheduler=scheduler,
                dynamic_context_parallel=dynamic_cp,
                max_seqlen_per_dp_cp_rank=16,
            )

    def test_packed_sequence_shards_require_resolved_runtime_cp(self):
        with pytest.raises(ValueError, match="Runtime context_parallel_size"):
            ModelParallelConfig(
                tensor_parallel_num_weight_shards=4,
                tensor_parallel_num_sequence_shards=2,
                context_parallel_size=3,
                sequence_packing_scheduler="dp_balanced",
                max_seqlen_per_dp_cp_rank=16,
            )
