# MoE Recipes

This directory contains self-contained MoE training recipes. Each YAML file includes:

- `DEPENDENCIES`: PyTorch base image and Dockerfile content used for the recipe.
- `ENTRY`: Training entrypoint script (`pretrain_hybrid.py`).
- `ENV_VARS`: Environment variables expected by the runtime.
- `ARGS`: Megatron-LM training arguments.

## Recipe Index

<table>
  <thead>
    <tr>
      <th>Model</th>
      <th>Recipe</th>
      <th>GPUs</th>
      <th>TP/PP/EP/CP/ETP</th>
      <th>MBS/GBS/SL</th>
      <th>Features</th>
      <th>Median TFLOP/s/GPU</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">DeepSeek-V4-Pro</td>
      <td><a href="deepseek_v4_pro/gb300/mxfp8_THD64K_256GPU_TP1PP4EP64CP16_mok.yaml">GB300 MXFP8 THD 64K (PP4 + MoK)</a></td>
      <td>256</td>
      <td>1/4/64/16/1</td>
      <td>1/256/65536</td>
      <td>VPP4; THD packing; MoK; Muon; selective recompute; attn CG</td>
      <td>839.2</td>
    </tr>
    <tr>
      <td><a href="deepseek_v4_pro/gb300/mxfp8_THD64K_256GPU_TP1PP1EP64CP8_gtp.yaml">GB300 MXFP8 THD 64K (PP1 + GTP)</a></td>
      <td>256</td>
      <td>1/1/64/8/1</td>
      <td>1/256/65536</td>
      <td>GTP16/EGTP4/seq8; THD packing; HybridEP; Muon; full CG; chunked opt offload; activation offload</td>
      <td>859.1</td>
    </tr>
  </tbody>
</table>

Legend: TP = tensor parallel, PP = pipeline parallel, EP = expert parallel, CP = context parallel, ETP = expert tensor parallel, GTP = generalized tensor parallel weight shards (`--tensor-parallel-num-weight-shards`), EGTP = expert GTP weight shards (`--expert-tensor-parallel-num-weight-shards`), MBS = micro-batch size, GBS = global batch size, SL = sequence length, CG = CUDA graph, THD = packed variable-length batch layout. The tuple orders are `TP/PP/EP/CP/ETP` and `MBS/GBS/SL`.

## DeepSeek-V4 Pro GB300 MXFP8 THD 64K recipes

Both GB300 recipes train the full 61-layer + 1-MTP DeepSeek-V4 Pro HybridModel (`H=7168`, 384 routed experts, `mHC=4`, MXFP8 with FP8 parameter gather, strict FP32 `main_grad`, Muon optimizer) on 256 GB300 GPUs (64 four-GPU nodes, `--segment=16` so each EP64 group stays within one NVL72 domain) at `GBS=256`, `MBS=1`, `SL=65536` (`16,777,216` tokens/step, `23,748 TFLOP/GPU/step` unified FLOP accounting).

Both recipes use the same pinned ARM64 container stack built on `nvcr.io/nvidia/pytorch:26.09-py3` (NCCL `2.32.3`, CuTe DSL `4.8.1`, TransformerEngine `45a6d7cf` + PR #3160 strided batched GEMM, DeepEP/HybridEP `14101b03`, Mixture-of-Kittens `b1a40ec1`, FlashMLA `b7643bd5`, cuDNN Frontend `98ff541b`, Emerging-Optimizers `6ea48403`).

These are mock-data, forced-routing throughput recipes and do not establish training convergence. Keep numerical checks enabled for qualification and disable them only for timed runs.

### PP4 + MoK (`mxfp8_THD64K_256GPU_TP1PP4EP64CP16_mok.yaml`)

- Uses `TP1/PP4/VPP4/EP64/CP16` with `moe_megakernel_backend: mok`, selective recomputation (`mla_up_proj`, `mhc` with `mhc_recompute_layer_num: 2`), and attention-only TransformerEngine CUDA graphs (`mhc_recompute_attn_cuda_graph_split: true`).
- The MoK `schedule_capacity_multiplier` of `0.0625` in `moe_megakernel_backend_config` is sized for forced, balanced routing. Raise it before training on real data with learned routing (the MoK default is `0.5`; `1.0` avoids schedule-table overflow on unbalanced routing at higher memory cost).

### PP1 + GTP (`mxfp8_THD64K_256GPU_TP1PP1EP64CP8_gtp.yaml`)

- Eliminates pipeline parallelism (`PP1`) using Generalized Tensor Parallelism: `GTP16` (`--tensor-parallel-num-weight-shards 16`), `EGTP4` (`--expert-tensor-parallel-num-weight-shards 4`), and `--tensor-parallel-num-sequence-shards 8` (folding runtime `CP=8` inside the same intra-NVL72 `GTP16` domain with `context_parallel_size: 1`).
- Runs `cuda_graph_impl: full_iteration` (3 eager warmup steps, step 4 capture, steps 5–30 replay) paired with `chunked_optimizer_state_offload: true` (`512 MB` chunks, deferred prefetch), fine-grained activation offloading (`core_attn`, `attn_proj`, `fused_group_mlp`, fraction `0.82`, `136 GiB` pinned buffer), selective recomputation (`mla_up_proj`, `mhc` with `mhc_recompute_layer_num: 4`), dense symmetric-memory wgrad reduce-scatter (`--gtp-remat-nccl-ub`, `NCCL_NVLS_ENABLE=1`), and native HybridEP (no MoK megakernel).
- Sets `TORCHINDUCTOR_COMPILE_THREADS=1` to avoid multi-rank `SubprocPool` fork deadlocks and reduce host RSS (`~8.2 GB` lower average RSS).
- Requires chunked BF16 requantization staging (`_BF16_REQUANTIZE_CHUNK_BYTES = 64 MiB` in `Float16OptimizerWithFloat16Params._copy_main_params_to_model_params_via_bf16`) to avoid an `~11.54 GiB` transient HBM spike across ungathered local expert weights under `expt_dp_size == 1`.
- For extra GPU HBM headroom (`~250 GiB` vs `274.55 GiB` device memory used, with only `~0.4%` lower median throughput), re-add `shared_experts` to `recompute_modules` and disable `gtp_remat_nccl_ub` / `NCCL_NVLS_ENABLE=0`.

### Measured Performance (256×GB300, Unified `23,748 TFLOP/GPU/step`)

| Recipe | Measured steps | Median step (ms) / TFLOP/s/GPU | Steady window median (ms) / TFLOP/s/GPU | Best step (ms) / TFLOP/s/GPU | Peak allocated / Total device HBM (GiB/GPU) |
| --- | --- | --- | --- | --- | --- |
| PP4 + MoK (`TP1/PP4/EP64/CP16`) | 6–50 (steady: 21–50) | `28,298.1` / **839.2** | `28,178.2` / **842.8** | `27,697.7` / **857.4** | `216.95` / `267.48` |
| PP1 + GTP (`TP1/PP1/EP64/CP8`, `GTP16/EGTP4`) | 6–30 (steady: 11–30) | `27,643.4` / **859.1** | `27,518.2` / **863.0** | `27,231.6` / **872.1** | `200.20` / `274.55` |

Both 256-GPU runs completed all iterations cleanly with `0` skipped iterations, `0` NaN iterations, finite losses and gradient norms, and `0` iterations above 30s in the GTP replay window (mean over steps 6–30: `27,934.4 ms` / `850.6 TFLOP/s/GPU`; host RSS `MaxRSS = 259.7 GB`, `AveRSS = 228.5 GB`).
