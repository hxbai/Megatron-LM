<!-- Adapted from https://github.com/yuzhongw-nvidia/Megatron-LM at
6564c4a7f2b5d9ce506737770f8c8520bb823ffa, BSD-3-Clause. -->

# Tensor-parallel Muon configuration

`--muon-tp-mode` selects the Newton-Schulz execution mode for dense weights.
`--muon-expert-tp-mode` optionally selects a different mode for routed experts;
unset, it inherits the dense mode. Shared experts remain in the dense family.
For example, `--muon-tp-mode auto --muon-expert-tp-mode layer_sharded` keeps dense
weights on TensorParallelMuon and uses LayerShardedMuon for routed experts.
Layer sharding requires the layer-wise distributed optimizer. Dense
`layer_sharded` requires `--muon-no-split-qkv`; expert layer sharding can coexist
with dense QKV or per-head splitting.

Semantic expert identity (`param.expert_tp`) is distinct from gradient
communication (`is_expert_parallel`). At EP1 with matching dense/expert TP and
GTP sizes, an expert can use dense gradient communication while still selecting
its expert optimizer mode. Scalar optimizer groups retain their own dense or
expert DistributedOptimizer communication domain.

## Duplicated-GTP batching

`--muon-ns-batch-size` defaults to 1 and preserves the per-matrix execution path.
With values greater than 1, duplicated Muon batches compatible GTP-sharded
matrices into one gather and one batched Newton-Schulz call. Weights needing TP
sharding or split-QKV keep their existing path. `--muon-ns-batch-max-mb` bounds
the gathered FP32 momentum per batch (default 2048 MiB); a matrix is atomic.
`--muon-ns-gather-ahead` optionally issues gathers on a side stream ahead of
compute (default 0). Each in-flight gather needs additional storage.

Batched GEMMs may round differently from separate GEMMs. Version checks require
an Emerging Optimizers release supporting batched Newton-Schulz and, when
requested, batched SYRK. Benchmark numerical behavior and transient memory before
increasing either batching or gather-ahead in a training recipe.

## Chunked optimizer state offload

Offload is disabled by default. For Muon, enable
`--chunked-optimizer-state-offload` with BF16, the layer-wise distributed
optimizer, and `--second-order-optimizer-grad-collective all-reduce` (the compact
layout). A positive `--optimizer-state-offload-fraction` selects parameter
bundles; zero disables the feature. It stores tensor states and FP32 masters on
CPU between updates, while computing the optimizer update on GPU. This is
separate from activation CPU stashing and `--optimizer-cpu-offload`.

`--optimizer-state-offload-chunk-size-mb` sets a soft tensor-state staging target.
Zero restores selected state together. Each parameter is atomic, and master
weights use a full restore window regardless of the chunk target. Dense/expert
chunk boundaries respect collective domains. Pinned host buffers share arena
blocks; nested optimizer managers share transfer streams and staging windows.
Later Muon children stage their state immediately before their own update.
LayerShardedMuon rebuilds homes for the current chunk and retains local
parameter-layout ownership.

Exactly TensorParallelMuon and LayerShardedMuon are supported as offloaded Muon
children. AdaptiveMuon has a different state schema and is rejected. The scalar
Adam sibling uses the DistributedOptimizer offload path.

Chunked state offload rejects optimizer CUDA graphs, full-iteration CUDA graphs,
Megatron-FSDP and the padded Muon layout. Optimizer checkpoint I/O requires
`torch_dist`; optimizer saves must be synchronous because asynchronous writers
could retain reusable pinned buffers. These restrictions are checked for CLI and
typed config users. The feature does not reduce the full weight-gradient scratch
buffer allocated by the first backward pass.

## Validation

CPU planner, allocation and lifecycle regressions are in
`tests/unit_tests/optimizer/test_chunked_optimizer_state_offload.py` and CLI
registration checks in `tests/unit_tests/optimizer/test_muon_cli.py`. Hybrid mode
selection is covered by `tests/unit_tests/optimizer/test_hybrid_muon_dispatch.py`.
CUDA and distributed cases also exist in the offload test module,
`tests/unit_tests/test_emerging_optimizers.py`, and the layer-sharded optimizer
unit tests. CPU checks do not establish CUDA transfer correctness, distributed
numerical parity, or full-model training performance.
