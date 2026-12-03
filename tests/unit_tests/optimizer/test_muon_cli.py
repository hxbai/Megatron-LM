# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exercise argument registration for optional Muon and state-offload features."""

import argparse

from megatron.training.arguments import _add_regularization_args, _add_training_args


def test_muon_and_state_offload_arguments_register_together():
    parser = argparse.ArgumentParser()
    _add_regularization_args(parser)
    _add_training_args(parser)
    defaults = parser.parse_args([])
    assert defaults.muon_expert_tp_mode is None
    assert defaults.muon_ns_batch_size == 1
    assert defaults.muon_ns_gather_ahead == 0
    assert not defaults.chunked_optimizer_state_offload
    args = parser.parse_args(
        [
            '--muon-tp-mode',
            'auto',
            '--muon-expert-tp-mode',
            'layer_sharded',
            '--muon-ns-batch-size',
            '8',
            '--muon-ns-batch-max-mb',
            '64',
            '--muon-ns-gather-ahead',
            '2',
            '--chunked-optimizer-state-offload',
            '--optimizer-state-offload-chunk-size-mb',
            '128',
            '--optimizer-state-offload-fraction',
            '0.5',
        ]
    )
    assert args.muon_expert_tp_mode == 'layer_sharded'
    assert (args.muon_ns_batch_size, args.muon_ns_batch_max_mb, args.muon_ns_gather_ahead) == (
        8,
        64,
        2,
    )
    assert args.chunked_optimizer_state_offload
    assert args.optimizer_state_offload_chunk_size_mb == 128
    assert args.optimizer_state_offload_fraction == 0.5
