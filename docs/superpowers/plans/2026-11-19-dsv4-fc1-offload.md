# DSv4 FC1 Offload Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Prepare an OCI-JHB comparison against job 2036258 that adds only eager expert FC1 activation offload.

**Architecture:** Keep PP2/VPP4/CP16, dense GTP8/expert GTP2, GBS32, MXFP8, mHC and MoE activation recomputation, and TE attention graphs. Permit only unfused split-quantize FC1 offload outside those graphs. Preserve the guard on GroupedTensor, fused, attention and normalization offload combinations.

**Tech Stack:** Megatron Core, Transformer Engine, HybridEP, PyTorch, Agentic MCore, Slurm.

**Spec:** User request: "不行，试试fc1 offload"; current recipe and allocator evidence in `/tmp/dsv4-gtp-moe-act-retry1-prep`.

## Global Constraints

- Use the existing integration branch and preserve its pending work.
- CP16 is required. Keep attention CUDA graphs and `moe_act` recomputation.
- `expert_fc1` offloads FC1's saved input, not its output.
- Use the existing pinned JHB image and workspace; no dependency or link changes.
- GPU validation and training require a printed exact command and later approval.

## Review Focus

- Offload stays outside attention capture and does not capture mHC recomputation.
- Reference gradients must come from a run with offload disabled.
- Warmup and multiple changed-input steps must actually transfer nonzero bytes.
- Legacy HybridEP handles uneven per-rank token counts under MXFP8.
- Unsupported captured or GroupedTensor offload combinations remain rejected.

### Task 1: Narrow compatibility and model parity coverage

- [x] Add acceptance/rejection tests and observe the current offload guard fail.
- [x] Permit only `expert_fc1` offload with the existing mHC attention split, unfused experts, and split-quantize execution.
- [x] Add real model capture/replay parity with offload disabled in the reference and reset offload state after each iteration.
- [x] Run host configuration regressions and formatting.

### Task 2: Legacy HybridEP FC1 offload regression

- [ ] Exercise two MoE layers for multiple changing-input steps, BF16 and MXFP8, with uneven EP inputs and `moe_act` recomputation.
- [ ] Compare outputs, input gradients and all parameter gradients with offload disabled; require nonzero offload bytes.
- [ ] Keep unsupported GroupedTensor FC1 offload tests skipped and unchanged.

### Task 3: Prepare the controlled cluster experiment

- [x] Create a recipe overlay with only FC1 offload settings and a new run identity.
- [x] Prepare strict, no-skip four-GPU validation followed conditionally by the 256-GPU run.
- [ ] Preview and apply the explicit verified file sync, run target preflight/dry-run, and print the exact command for approval.

Preparation evidence: 25 host checks passed; GPU numerical checks are prepared and await launch approval. Independent review found cached summary accounting insufficient; the tests now observe real per-step D2H/H2D copies. Target sync, launch dry-run and scheduler test-only checks passed. No job has been submitted.
