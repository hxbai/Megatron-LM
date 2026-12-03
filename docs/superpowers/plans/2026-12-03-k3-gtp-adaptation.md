# K3 GTP adaptations for DSv4

> Implement the user-approved selective port in the existing integration branch. Keep each subsystem independently reviewable.

**Goal:** Add the missing reusable K3 improvements without replacing the existing DSv4 GTP/TE integration or changing submitted experiments.

**Architecture:** Reuse the current process-group layout and optimizer abstractions. Enable packed sequence shards only for layouts supported by the packing scheduler. Preserve default behavior for new optimizer and communication options.

**Scope:** The approved recommendation in this conversation: THD sequence shards; failed-autotune allocation cleanup; missing dense/expert Muon modes, batching, gather-ahead and chunked state offload; applicable remaining GTP correctness changes. Checkpoint conversion and K3-specific model layers are deferred.

## Constraints

- Work from `550bedf806` in the current clean integration checkout; no cluster submission or deployment.
- Preserve existing TE graph adapter, FC1 offload, interleave and HybridEP padding changes.
- Use explicit process groups in new core code.
- Preserve upstream attribution; derived files identify source revision and license in their headers.
- Keep diagnostics and optimizer offload opt-in. Do not change benchmark recipes automatically.
- Run focused behavior tests and formatting checks. Distinguish CPU checks from unavailable CUDA/distributed validation.

## Tasks

- [x] THD: narrow `model_parallel_config.py` packing guard; test CP peer/sample-owner mapping and rejected layouts in `test_gtp_parallel_layout.py`. Allow only static dp_balanced with configured CP=1 or no remaining GTP batch shards.
- [x] Autotune: release exception-cycle tensor references after a failed trial in `tuning/interception.py`; test real cycle collection, successful trials and repeated installation.
- [x] Muon: selectively adapt `6564c4a` optimizer components and configuration; preserve existing layer-sharded support and validate offload/domain boundaries, dense/expert mode dispatch, state preservation and batching.
- [x] GTP: compare `019e0775` against the current implementation; add missing correctness paths and corresponding regressions, retaining current capture ownership and explicit group interfaces. Assess router-probability lifetime independently.
- [x] Integrate: inspect cross-task configuration/import dependencies, run targeted tests and formatting, review the final diff, and record remaining GPU verification limits.

## Review focus

Packed CP peers must receive the same sample and metadata; dynamic CP and non-contiguous layouts must remain rejected. Optimizer offload must preserve FP32 master/state identity and collective-domain ordering. Recompute and variable accumulation must not drop gradients. Capture/replay must preserve stream/event lifetimes. Failure cleanup must not change successful autotune timings.

## Sources

- https://github.com/yuzhongw-nvidia/Megatron-LM/commit/d68afdc445f0d313ba815ab6aed4c822e8da3fe6
- https://github.com/yuzhongw-nvidia/Megatron-LM/commit/180b2db639b76f5c51bf4bbdc0ccf1dd4662b73b
- https://github.com/yuzhongw-nvidia/Megatron-LM/commit/6564c4a7f2b5d9ce506737770f8c8520bb823ffa
- https://github.com/yuzhongw-nvidia/Megatron-LM/commit/019e0775b563e0a351dfa7bbacf00ef4d47c248a

## Validation notes

- THD: 18 isolated CPU cases passed, including real `DpBalancedScheduler` and packed-microbatch metadata. GPU collectives were not run.
- Autotune: the new regression failed before the fix with two retained-tensor failures; afterward 81 host cases passed, with three CUDA/distributed/import-dependent cases deselected. The host runner substitutes only the unused device benchmark provider; actual Triton policy/interception code runs.
- Training offload integration: five expected failures before wiring, then seven CPU cases passed. Coverage includes disabled/fraction-zero behavior, compact FP8 synchronization, shared-buffer MXFP8 staging, mixed paths, and custom finalizer preservation/replacement. The runner extracts the real training functions to avoid unavailable CUDA imports; transfers are mocked.
- DDP lifecycle: four regressions failed before the fix; all seven CPU cases passed afterward. Typed runtime policy: eight CPU cases cover full-iteration graphs, checkpoint formats/conversion, asynchronous optimizer saves, FSDP, and disabled offload.
- GTP: 13 runtime, three placement, and eight existing TE-adapter CPU cases passed. Native checkpoint exception recovery, FP8 ownership, eager/captured reduce-scatter buffers, current-window accumulation, and pre-scaling FP32 embedding gradients are covered. Added real GPU regressions remain unexecuted.
- Independent review found and resolved an undefined upstream-only FP8 flag and divergent gather participation on ranks without locally owned Muon matrices. A separate Muon review fixed delayed batch-plan validation; first-use plans now verify before matrix collectives and three CPU guard cases pass.
- Muon/offload: 37 CPU planner, storage, lifecycle, configuration, factory-validation, and CLI registration cases passed; nine CUDA cases were skipped. A separate actual hybrid-child prefetch lifecycle check also passed. The isolated harness imports the offloader/config normally and executes actual optimizer class bodies without optional CUDA bootstrap imports. These checks do not execute Emerging Optimizers numerical kernels or NCCL collectives.
- Missing upstream offload dependencies include training lifecycle, DDP pin/reset consumers, shared staging pools, and checkpoint hooks. Chunked optimizer-state offload explicitly rejects full-iteration CUDA graphs; existing benchmark recipes remain unchanged.
- Router-probability release has no call site in the referenced patch and remains deferred. Checkpoint conversion, K3 model layers, and larger grouped-edge/symmetric scheduling changes remain out of scope.

## Local commits

- `9410d763b7`: safe packed THD sequence sharding.
- `28999594e2`: failed Triton autotune cleanup.
- `287984ce38`: GTP recompute, ownership, gradients, and model placement.
- Muon/offload and this validation record form the final commit.
