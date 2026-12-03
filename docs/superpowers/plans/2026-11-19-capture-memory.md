# Capture Memory Diagnostic Plan

> Execute inline as a continuation of the approved DSv4 OOM investigation.

**Goal:** Save the graph pool before replay can fail, and capture OOMs on ranks outside the normal sample.

**Architecture:** Keep allocator diagnostics opt-in through `record_memory_history`. Add an all-rank history option and configurable history capacity; keep routine dumps restricted to `profile_ranks`. Dump immediately after TE graph creation and wait for the sampled writers before proceeding.

**Constraints:** Same model, input shapes, PP2/VPP4/CP16/GTP8/EGTP2, graph scopes, recompute, image and optimizer as job 2009365. No new scheduler submission until the exact prepared command receives later approval. Preserve existing GTP adapter edits.

- [x] Add focused regressions for unsampled OOM recording, history capacity, phase filenames, disabled diagnostics, and the writer barrier.
- [x] Observe failures, then implement the config options and capture-boundary dump.
- [x] Run CPU behavioral checks and formatting; distinguish these from GPU validation.
- [x] Prepare a separate diagnostic recipe, sync only verified files, and validate target-local dry-run and scheduler feasibility.
- [ ] Present the exact submission command and wait for approval under agentic-mcore-launch.
