# GTP communication ownership in TE graphs

**Goal:** Fix the capture failure in OCI-JHB job 1992897 while retaining the existing DSv4 configuration.

**Architecture:** Wrap graphable modules for TE warmup and capture, retaining their original parameters and graph scopes. Reuse GTP's capture-local communication tracker to drain and join forward and backward work inside each graph. Returned replay callables publish parameters and reproduce GTP's gradient-ready notifications.

**Tech stack:** PyTorch autograd, Transformer Engine make_graphed_callables, existing GTP capture helpers.

**Spec/evidence:** `/tmp/dsv4-pp2-cp16-gtp8-mhc4-prep/capture-diagnosis/diagnosis.json` and the exact runtime TE source beside it.

## Constraints

- Keep TP1/PP2/VPP4/CP16/EP64, dense GTP8/expert GTP2 and mHC group size 4.
- Keep the existing image and TE installation; implement the adaptation in MCore.
- Capture stream joins must execute before TE exits each graph context.
- Preserve asynchronous prefetch handoffs through TE's additional warmup.
- Preserve all finalization occurrences and wait for communication before notifying DDP.
- Prepare a small GPU regression; any new Slurm submission requires exact-command review and later approval.
- Existing integration branch is the requested working branch. Do not push.

## Work

- [x] Reproduce the existing forward capture failure with an isolated execution of the actual helper and modeled CUDA streams. The same fixture passes against the adapted helper.
- [x] Add focused capture/backward/replay behavioral regressions, including failure cleanup and parameter readiness. Eight isolated CPU tests pass.
- [x] Implement a TE wrapper and connect it to TECudaGraphHelper, including warmup-state preservation and persistent wgrad rings.
- [x] Run focused CPU regressions, syntax and formatting checks; review failure cleanup and graph indexing. Independent source review found no remaining confirmed defects after fixing mode-switch fallback.
- [x] Prepare a real multi-GPU eager/capture/replay gradient comparison using the deployed image. Source/script checksums and exact-script sbatch --test-only passed on OCI-JHB; pytest is present in the image.
- [x] Obtain approval for the displayed one-node/four-GPU/15-minute submission and run the real CUDA regression. OCI-JHB 1994444 completed CUDA capture and entered replay, then failed readiness-count parity on all four ranks; no CUDA capture error or OOM.
- [x] Reproduce and fix stale RS finalization state across graph/eager execution. A new asynchronous RS inherited `_already_finalized=True`, suppressing its gradient add and notification. The focused CPU regression fails before the fix (0 instead of 3) and passes after resetting the marker for each new RS. Preserve separate eager/replay assertions and print successful GPU parity steps.
- [x] Approve and run the updated four-GPU regression. OCI-JHB 1996281 completed in 1m29s, exit 0:0: both tests passed on all four ranks. Three changed-input/updated-weight replay steps passed output, dgrad, main_grad and readiness parity after the RS-state fix.
- [x] Exercise the full DSv4 attention/CP16/mHC/MXFP8 capture path. OCI-JHB 1996545 completed capture in 56.1s with no unjoined-stream error; two warmup iterations completed.
- [ ] Complete full-model replay validation: iteration 3 forward failed in eager MoE fc2 output allocation (ranks 65/102). The allocator reported 63.66 GiB in private pools; distinguish graph-pool ownership with memory snapshots before choosing a memory fix. No steady-state performance or full-model numerical claim yet.

## Review focus

- Several graph outputs must start one backward tracker and finalize once.
- Repeated parameters must retain repeated DDP ready notifications.
- Warmup must not leave handles or consume a preceding graph's readiness.
- Replay must wait for shared ring storage and publish ahead-of-module parameter reads.
- Exceptions must not leave global capture tracking or the wrapper installed on original modules.
