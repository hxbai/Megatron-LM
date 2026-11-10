# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fused CSA sparse-attention wrappers for the SBHD integration path.

Mirrors the three integration paths of the old standalone ``dsa_kernels``
package, but built on top of

* :mod:`cudnn.deepseek_sparse_attention` (a.k.a. ``DSA``) — CuTe-DSL backward
  + indexer score kernels + TRT-LLM radix top-K, shipped as part of
  cuDNN Frontend.
* :mod:`flash_mla` — production sparse-attention forward kernel, expected to
  be available as a separate PyPI package.

Public API:

* ``build_flat_topk_idxs`` / ``local_to_global_flat`` — index helpers.
* ``csa_sparse_attn`` — Path A / Path C step 2, differentiable sparse attention.
* ``indexer_topk`` — Path C inference indexer scoring + top-K.
* ``fused_csa_indexer_sparse_attn`` — Path B training, fused indexer loss +
  sparse attention with shared backward.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional, Tuple

import torch
from torch import Tensor

from megatron.core.ops.attention.csa.output_rope import (
    OutputRopeParams,
    undo_output_rope_for_backward,
)
from megatron.core.quantization.indexer_quantization import (
    HAVE_TE_MXFP8,
    HAVE_TRITON,
    IndexerMXFP8QuantizationBuffers,
    create_indexer_mxfp8_quantization_buffers,
    indexer_mxfp8_scale_shape,
    indexer_mxfp8_thd_scale_capacity,
    indexer_mxfp8_thd_scale_shape,
    make_indexer_mxfp8_scale_cu_seqlens,
    quantize_indexer_mxfp8,
    refresh_indexer_mxfp8_scale_cu_seqlens,
)

from ..dsa_cudnn_kernels import _get_head_padding, _pad_attn_target_heads
from .csa_teacher_lse import csa_teacher_lse_unsupported_reason, fused_csa_teacher_lse

# ---------------------------------------------------------------------------
# Lazy kernel imports
# ---------------------------------------------------------------------------


_flash_mla_sparse_fwd = None
_DSA = None

_CSA_TEACHER_LSE_CHUNK_MAX_BYTES = 1024 * 1024 * 1024


@dataclass(frozen=True)
class _BSHDCompactIndexerGeometry:
    """Static BSHD geometry for a caller-owned compact workspace."""

    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    topk: int
    ratio: int
    return_softmax: bool
    precision: str = "bf16"


@dataclass(frozen=True)
class _THDCompactIndexerGeometry:
    """Static THD geometry for a caller-owned compact workspace."""

    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    batch_size: int
    has_q_causal_offsets: bool
    topk: int
    ratio: int
    max_seqlen_q: int
    max_seqlen_k: int
    return_softmax: bool
    precision: str = "bf16"


@dataclass
class MXFP8IndexerWorkspace:
    """Caller-owned TE quantization destinations and packed Indexer scales."""

    q_buffers: IndexerMXFP8QuantizationBuffers
    k_buffers: IndexerMXFP8QuantizationBuffers
    q_scale: Tensor
    k_scale: Tensor
    cu_seqlens_q_scale_padded: Tensor | None = None
    cu_seqlens_k_scale_padded: Tensor | None = None


@dataclass
class BSHDCompactIndexerWorkspace:
    """Persistent compact BSHD capture metadata and MXFP8 storage."""

    cand_buffer_numel: int
    geometry: _BSHDCompactIndexerGeometry
    mxfp8: MXFP8IndexerWorkspace | None = None

    def matches_shape(
        self,
        *,
        q_shape: tuple[int, ...],
        k_shape: tuple[int, ...],
        device: torch.device,
        topk: int,
        ratio: int,
        return_softmax: bool,
        precision: str = "bf16",
    ) -> bool:
        """Return whether static BSHD metadata matches this workspace."""
        if len(q_shape) != 4 or len(k_shape) != 3:
            return False
        batch_size, seqlen_q, num_heads, head_dim = q_shape
        k_batch, seqlen_k, k_head_dim = k_shape
        mxfp8_valid = self.mxfp8 is None
        if precision == "mxfp8":
            mxfp8 = self.mxfp8
            q_scale_shape = indexer_mxfp8_scale_shape(batch_size, seqlen_q, num_heads, head_dim)
            k_scale_shape = indexer_mxfp8_scale_shape(batch_size, seqlen_k, 1, k_head_dim)
            mxfp8_valid = mxfp8 is not None and all(
                (
                    tuple(mxfp8.q_buffers.input_shape) == q_shape,
                    mxfp8.q_buffers.data.device == device,
                    tuple(mxfp8.k_buffers.input_shape) == k_shape,
                    mxfp8.k_buffers.data.device == device,
                    mxfp8.q_scale.device == device,
                    mxfp8.q_scale.dtype == torch.float8_e8m0fnu,
                    tuple(mxfp8.q_scale.shape) == q_scale_shape,
                    mxfp8.q_scale.is_contiguous(),
                    mxfp8.k_scale.device == device,
                    mxfp8.k_scale.dtype == torch.float8_e8m0fnu,
                    tuple(mxfp8.k_scale.shape) == k_scale_shape,
                    mxfp8.k_scale.is_contiguous(),
                    mxfp8.cu_seqlens_q_scale_padded is None,
                    mxfp8.cu_seqlens_k_scale_padded is None,
                )
            )
        return all(
            (
                precision in ("bf16", "mxfp8"),
                self.geometry.precision == precision,
                self.geometry.q_shape == q_shape,
                self.geometry.k_shape == k_shape,
                self.geometry.topk == topk,
                self.geometry.ratio == ratio,
                self.geometry.return_softmax == return_softmax,
                batch_size == k_batch,
                head_dim == k_head_dim,
                isinstance(self.cand_buffer_numel, int) and self.cand_buffer_numel >= 0,
                mxfp8_valid,
            )
        )

    def matches(
        self,
        *,
        q: Tensor,
        k: Tensor,
        topk: int,
        ratio: int,
        return_softmax: bool,
        precision: str = "bf16",
    ) -> bool:
        """Return whether this workspace can serve the current BSHD call."""
        inputs_valid = all(
            (
                q.dtype == torch.bfloat16,
                k.dtype == torch.bfloat16,
                q.device == k.device,
                q.is_contiguous(),
                k.is_contiguous(),
            )
        )
        if not inputs_valid or not self.matches_shape(
            q_shape=tuple(q.shape),
            k_shape=tuple(k.shape),
            device=q.device,
            topk=topk,
            ratio=ratio,
            return_softmax=return_softmax,
            precision=precision,
        ):
            return False
        if precision == "mxfp8":
            assert self.mxfp8 is not None
            return self.mxfp8.q_buffers.matches(q) and self.mxfp8.k_buffers.matches(k)
        return True

    def validate(
        self,
        *,
        q: Tensor,
        k: Tensor,
        topk: int,
        ratio: int,
        return_softmax: bool,
        precision: str = "bf16",
    ) -> None:
        """Validate caller-owned BSHD state before dispatch."""
        if not self.matches(
            q=q, k=k, topk=topk, ratio=ratio, return_softmax=return_softmax, precision=precision
        ):
            raise ValueError(
                "BSHD compact_workspace does not match the current buffers or static geometry; "
                "prepare a workspace for this exact call during eager warmup."
            )


@dataclass
class THDCompactIndexerWorkspace:
    """Persistent compact THD offsets, capture metadata, and MXFP8 storage."""

    cand_batch_offsets: Tensor
    cand_buffer_numel: int
    geometry: _THDCompactIndexerGeometry
    mxfp8: MXFP8IndexerWorkspace | None = None

    def matches(
        self,
        *,
        q: Tensor,
        k: Tensor,
        topk: int,
        ratio: int,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        q_causal_offsets: Tensor | None,
        return_softmax: bool,
        precision: str = "bf16",
    ) -> bool:
        """Return whether this workspace can serve the current static indexer geometry."""
        geometry = self.geometry
        batch_size = geometry.batch_size
        inputs_valid = all(
            (
                q.dtype == torch.bfloat16,
                k.dtype == torch.bfloat16,
                tuple(q.shape) == geometry.q_shape,
                tuple(k.shape) == geometry.k_shape,
                q.device == k.device,
                q.is_contiguous(),
                k.is_contiguous(),
            )
        )
        cu_seqlens_valid = all(
            tensor.device == q.device
            and tensor.dtype == torch.int32
            and tensor.ndim == 1
            and tensor.numel() == batch_size + 1
            and tensor.is_contiguous()
            for tensor in (cu_seqlens_q, cu_seqlens_k)
        )
        q_causal_offsets_valid = (
            q_causal_offsets is None
            if not geometry.has_q_causal_offsets
            else (
                q_causal_offsets is not None
                and q_causal_offsets.device == q.device
                and q_causal_offsets.dtype == torch.int32
                and q_causal_offsets.ndim == 1
                and q_causal_offsets.numel() == batch_size
                and q_causal_offsets.is_contiguous()
            )
        )
        mxfp8_valid = self.mxfp8 is None
        if precision == "mxfp8":
            mxfp8 = self.mxfp8
            q_scale_shape = indexer_mxfp8_thd_scale_shape(
                indexer_mxfp8_thd_scale_capacity(q.shape[0], batch_size, q.shape[1]),
                q.shape[1],
                q.shape[2],
            )
            k_scale_shape = indexer_mxfp8_thd_scale_shape(
                indexer_mxfp8_thd_scale_capacity(k.shape[0], batch_size, 1), 1, k.shape[1]
            )
            scale_prefixes_valid = mxfp8 is not None and all(
                prefix is not None
                and prefix.device == q.device
                and prefix.dtype == torch.int32
                and prefix.ndim == 1
                and prefix.numel() == batch_size + 1
                and prefix.is_contiguous()
                for prefix in (mxfp8.cu_seqlens_q_scale_padded, mxfp8.cu_seqlens_k_scale_padded)
            )
            mxfp8_valid = (
                mxfp8 is not None
                and scale_prefixes_valid
                and all(
                    (
                        mxfp8.q_scale.device == q.device,
                        mxfp8.q_scale.dtype == torch.float8_e8m0fnu,
                        tuple(mxfp8.q_scale.shape) == q_scale_shape,
                        mxfp8.q_scale.is_contiguous(),
                        mxfp8.k_scale.device == q.device,
                        mxfp8.k_scale.dtype == torch.float8_e8m0fnu,
                        tuple(mxfp8.k_scale.shape) == k_scale_shape,
                        mxfp8.k_scale.is_contiguous(),
                        mxfp8.q_buffers.matches(q),
                        mxfp8.k_buffers.matches(k),
                    )
                )
            )
        static_valid = (
            precision in ("bf16", "mxfp8")
            and inputs_valid
            and geometry.precision == precision
            and geometry.topk == topk
            and geometry.ratio == ratio
            and geometry.max_seqlen_q == max_seqlen_q
            and geometry.max_seqlen_k == max_seqlen_k
            and geometry.return_softmax == return_softmax
            and cu_seqlens_valid
            and q_causal_offsets_valid
            and self.cand_batch_offsets.device == q.device
            and self.cand_batch_offsets.dtype == torch.int64
            and self.cand_batch_offsets.ndim == 1
            and self.cand_batch_offsets.numel() == batch_size + 1
            and self.cand_batch_offsets.is_contiguous()
            and isinstance(self.cand_buffer_numel, int)
            and self.cand_buffer_numel >= 0
            and mxfp8_valid
        )
        return static_valid

    def validate(
        self,
        *,
        q: Tensor,
        k: Tensor,
        topk: int,
        ratio: int,
        cu_seqlens_q: Tensor,
        cu_seqlens_k: Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        q_causal_offsets: Tensor | None,
        return_softmax: bool,
        precision: str = "bf16",
    ) -> None:
        """Validate static workspace metadata without synchronizing."""
        if not self.matches(
            q=q,
            k=k,
            topk=topk,
            ratio=ratio,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            q_causal_offsets=q_causal_offsets,
            return_softmax=return_softmax,
            precision=precision,
        ):
            raise ValueError(
                "THD compact_workspace does not match the current buffers or static geometry; "
                "prepare a compatible workspace during eager warmup."
            )


def _compact_indexer_available(q: Tensor, k: Tensor, precision: str) -> bool:
    """Return whether this device/frontend can dispatch compact Top-K."""
    _ensure_dsa_namespace()
    try:
        compact_wrapper = getattr(_DSA, "indexer_forward_top_k_wrapper", None)
    except (AttributeError, ImportError):
        compact_wrapper = None
    return (
        precision in ("bf16", "mxfp8")
        and (precision != "mxfp8" or (HAVE_TE_MXFP8 and HAVE_TRITON))
        and callable(compact_wrapper)
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and torch.cuda.get_device_capability(q.device)[0] >= 10
    )


def bshd_compact_indexer_available(q: Tensor, k: Tensor, precision: str = "bf16") -> bool:
    """Return whether this device/frontend can dispatch compact BSHD Top-K."""
    return _compact_indexer_available(q, k, precision)


def thd_compact_indexer_available(q: Tensor, k: Tensor, precision: str = "bf16") -> bool:
    """Return whether this device/frontend can dispatch compact THD Top-K."""
    return _compact_indexer_available(q, k, precision)


def _allocate_compact_candidate_buffer(numel: int, device: torch.device) -> Tensor:
    """Allocate candidate scratch in the active eager or CUDA-graph memory pool.

    The compact wrapper consumes this stage-1 output before returning, so the
    tensor must not be retained in the persistent workspace. During capture,
    its short lifetime lets serialized graphs reuse storage from their shared
    graph pool.
    """
    return torch.empty(numel, dtype=torch.float32, device=device)


def _allocate_compact_output_buffers(
    shape: tuple[int, ...], device: torch.device, return_softmax: bool
) -> dict[str, Tensor]:
    """Allocate compact outputs in the active eager or CUDA-graph memory pool.

    These tensors follow the captured forward's dataflow instead of being
    retained by the module. Keeping their ownership dispatch-local lets
    serialized CUDA graphs reuse their storage from a shared graph pool.
    """
    outputs = {
        "out_indices": torch.empty(shape, dtype=torch.int32, device=device),
        "out_logits": torch.empty(shape, dtype=torch.float32, device=device),
    }
    if return_softmax:
        outputs["softmax_out"] = torch.empty(shape, dtype=torch.float32, device=device)
    return outputs


def prepare_bshd_compact_indexer_workspace(
    q: Tensor,
    k: Tensor,
    *,
    topk: int,
    ratio: int,
    return_softmax: bool = False,
    precision: str = "bf16",
) -> BSHDCompactIndexerWorkspace | None:
    """Prepare persistent compact BSHD state before CUDA graph capture.

    ``q`` and ``k`` use the BSHD/BSD layouts consumed by
    :func:`_indexer_topk_core`. The workspace forces the upstream compact
    wrapper's single-launch mode so its candidate sizing is identical for
    BF16 and MXFP8. Candidate scratch and compact outputs are allocated by each
    dispatch, allowing a CUDA-graph capture pool to reuse them across serialized
    graphs.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("BSHD compact indexer workspace must be prepared before CUDA capture")
    if q.ndim != 4 or k.ndim != 3:
        raise ValueError(
            f"BSHD workspace expects q (B,S,H,D) and k (B,S,D), got {q.shape}, {k.shape}"
        )
    if not q.is_contiguous() or not k.is_contiguous():
        raise ValueError("BSHD workspace inputs must be contiguous")

    _ensure_dsa_namespace()
    size_helper = getattr(_DSA, "compress_topk_cand_buffer_size", None)
    if not bshd_compact_indexer_available(q, k, precision) or not callable(size_helper):
        return None

    batch_size, seqlen_q, num_heads, head_dim = q.shape
    k_batch, seqlen_k, k_head_dim = k.shape
    if batch_size != k_batch or head_dim != k_head_dim:
        raise ValueError("BSHD workspace q/k batch size and head dimension must match")
    cand_floats = size_helper(batch_size, seqlen_q, seqlen_k, ratio, microbatch_rows=0)
    device = q.device
    mxfp8_workspace = None
    if precision == "mxfp8":
        mxfp8_workspace = MXFP8IndexerWorkspace(
            q_buffers=create_indexer_mxfp8_quantization_buffers(q),
            k_buffers=create_indexer_mxfp8_quantization_buffers(k),
            q_scale=torch.empty(
                indexer_mxfp8_scale_shape(batch_size, seqlen_q, num_heads, head_dim),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            k_scale=torch.empty(
                indexer_mxfp8_scale_shape(batch_size, seqlen_k, 1, k_head_dim),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
        )
    return BSHDCompactIndexerWorkspace(
        cand_buffer_numel=int(cand_floats),
        geometry=_BSHDCompactIndexerGeometry(
            q_shape=tuple(q.shape),
            k_shape=tuple(k.shape),
            topk=topk,
            ratio=ratio,
            return_softmax=return_softmax,
            precision=precision,
        ),
        mxfp8=mxfp8_workspace,
    )


@torch.compile
def _refresh_thd_compact_cand_batch_offsets(
    destination: Tensor, cu_seqlens_q: Tensor, ratio: int, q_causal_offsets: Tensor | None
) -> None:
    """Refresh caller-owned THD candidate offsets from graph inputs."""
    cu_q = cu_seqlens_q.to(torch.int64)
    q_lengths = cu_q[1:] - cu_q[:-1]
    if q_causal_offsets is None:
        q_starts = torch.zeros_like(q_lengths)
    else:
        q_starts = q_causal_offsets.to(torch.int64)

    def prefix_candidate_count(length: Tensor) -> Tensor:
        quotient = torch.div(length, ratio, rounding_mode="floor")
        remainder = length - quotient * ratio
        return ratio * quotient * (quotient - 1) // 2 + quotient * (remainder + 1)

    per_sequence = prefix_candidate_count(q_starts + q_lengths) - prefix_candidate_count(q_starts)
    destination.zero_()
    torch.cumsum(per_sequence, dim=0, out=destination[1:])


def prepare_thd_compact_indexer_workspace(
    q: Tensor,
    k: Tensor,
    *,
    topk: int,
    ratio: int,
    cu_seqlens_q: Tensor,
    cu_seqlens_k: Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    q_causal_offsets: Tensor | None = None,
    return_softmax: bool = False,
    precision: str = "bf16",
) -> THDCompactIndexerWorkspace | None:
    """Prepare persistent compact THD state before CUDA graph capture.

    Returns None when the installed cuDNN Frontend or GPU does not expose
    the SM100 compact API. The sizing helper performs a GPU-to-host sync and
    therefore this function must never be called from inside graph capture.
    Eager warmup must prepare this workspace before any THD compact capture.
    Candidate scratch and compact outputs are allocated by each dispatch so a
    CUDA-graph capture pool can reuse that temporary storage across serialized
    graphs.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("THD compact indexer workspace must be prepared before CUDA capture")

    _ensure_dsa_namespace()
    size_helper = getattr(_DSA, "compress_topk_cand_buffer_size_thd", None)
    if not thd_compact_indexer_available(q, k, precision) or not callable(size_helper):
        return None

    cand_batch_offsets, cand_floats = size_helper(
        cu_seqlens_q, cu_seqlens_k, ratio, q_causal_offsets=q_causal_offsets
    )
    device = q.device
    # Sequence boundaries may change between graph capture and replay while
    # tensor shapes and maxima remain static. Reserve the geometry-wide upper
    # bound so refreshed candidate offsets always address valid storage.
    cand_floats = max(cand_floats, q.shape[0] * int(max_seqlen_k))
    mxfp8_workspace = None
    if precision == "mxfp8":
        q_buffers = create_indexer_mxfp8_quantization_buffers(q)
        k_buffers = create_indexer_mxfp8_quantization_buffers(k)
        cu_seqlens_q_scale_padded = make_indexer_mxfp8_scale_cu_seqlens(cu_seqlens_q, q.shape[1])
        cu_seqlens_k_scale_padded = make_indexer_mxfp8_scale_cu_seqlens(cu_seqlens_k, 1)
        batch_size = cu_seqlens_q.numel() - 1
        q_scale_capacity = indexer_mxfp8_thd_scale_capacity(q.shape[0], batch_size, q.shape[1])
        k_scale_capacity = indexer_mxfp8_thd_scale_capacity(k.shape[0], batch_size, 1)
        mxfp8_workspace = MXFP8IndexerWorkspace(
            q_buffers=q_buffers,
            k_buffers=k_buffers,
            q_scale=torch.empty(
                indexer_mxfp8_thd_scale_shape(q_scale_capacity, q.shape[1], q.shape[2]),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            k_scale=torch.empty(
                indexer_mxfp8_thd_scale_shape(k_scale_capacity, 1, k.shape[1]),
                dtype=torch.float8_e8m0fnu,
                device=device,
            ),
            cu_seqlens_q_scale_padded=cu_seqlens_q_scale_padded,
            cu_seqlens_k_scale_padded=cu_seqlens_k_scale_padded,
        )
    return THDCompactIndexerWorkspace(
        cand_batch_offsets=cand_batch_offsets,
        cand_buffer_numel=int(cand_floats),
        geometry=_THDCompactIndexerGeometry(
            q_shape=tuple(q.shape),
            k_shape=tuple(k.shape),
            batch_size=cu_seqlens_q.numel() - 1,
            has_q_causal_offsets=q_causal_offsets is not None,
            topk=topk,
            ratio=ratio,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            return_softmax=return_softmax,
            precision=precision,
        ),
        mxfp8=mxfp8_workspace,
    )


def _ensure_flash_mla():
    """Lazily import the FlashMLA sparse-forward kernel.

    FlashMLA ships ``flash_mla_sparse_fwd`` with a multi-head-KV signature;
    :func:`_csa_fwd_flash_mla` below is a thin adapter that unbatches the
    DSA-shape inputs and pads ``TopK`` and local query heads to the
    alignments expected by FlashMLA's SM90 / SM100 kernels.
    """
    global _flash_mla_sparse_fwd
    if _flash_mla_sparse_fwd is not None:
        return

    try:
        from flash_mla import flash_mla_sparse_fwd as _fwd
    except ImportError as e:
        raise ImportError(
            "FlashMLA is required for DSA sparse attention forward. "
            "Install from https://github.com/deepseek-ai/FlashMLA/tree/nv_dev "
            "so that `from flash_mla import flash_mla_sparse_fwd` succeeds."
        ) from e
    _flash_mla_sparse_fwd = _fwd


@lru_cache(maxsize=1)
def _get_topk_alignment() -> int:
    """Minimum ``TopK`` alignment required by the current GPU architecture.

    * SM90 : dual-warpgroup loop steps by 2 blocks → ``2 * B_TOPK = 128``
    * SM100: single-pipeline loop steps by 1 block → ``B_TOPK`` (64 for
      head64, 128 for head128). DSA uses ``D = 512`` which maps to the
      head64 kernel path → 64.
    """
    sm = torch.cuda.get_device_capability()
    if sm[0] >= 10:
        return 64
    return 128


def _csa_fwd_flash_mla(
    q: Tensor,
    kv: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
    d_v: int = 512,
    attn_sink: Optional[Tensor] = None,
    topk_length: Optional[Tensor] = None,
    indexer_topk: int = 0,
) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
    """DSA-shaped adapter around :func:`flash_mla.flash_mla_sparse_fwd`.

    Accepts flat (unbatched) tensors with global indices; pads ``TopK`` to
    the GPU-specific alignment; returns ``(out, lse, lse_indexer)``.
    """
    assert not (
        indexer_topk > 0 and topk_length is not None
    ), "indexer_topk > 0 requires non-compact mode (topk_length must be None)"
    _ensure_flash_mla()

    _total_S_q, actual_num_heads, _D = q.shape
    TopK = topk_idxs.shape[-1]
    topk_align = _get_topk_alignment()
    TopK_padded = (TopK + topk_align - 1) // topk_align * topk_align
    if TopK_padded != TopK:
        pad_width = TopK_padded - TopK
        topk_idxs = torch.nn.functional.pad(topk_idxs, (0, pad_width), value=-1)

    kv_3d = kv.unsqueeze(1)  # (total_S_kv, 1, D)  h_kv=1
    indices = topk_idxs.unsqueeze(1)  # (total_S_q, 1, TopK_padded) h_kv=1

    padded_num_heads = _get_head_padding(actual_num_heads)
    if padded_num_heads != actual_num_heads:
        q_padded = q.new_zeros((q.size(0), padded_num_heads, q.size(2)))
        q_padded[:, :actual_num_heads, :] = q
        q = q_padded

        if attn_sink is not None:
            attn_sink_padded = attn_sink.new_full((padded_num_heads,), float("-inf"))
            attn_sink_padded[:actual_num_heads] = attn_sink
            attn_sink = attn_sink_padded

    with torch.cuda.nvtx.range("flash_mla_sparse_fwd"):
        res = _flash_mla_sparse_fwd(
            q,
            kv_3d,
            indices,
            softmax_scale,
            d_v=d_v,
            attn_sink=attn_sink,
            topk_length=topk_length,
            indexer_topk=indexer_topk,
        )
        if indexer_topk > 0:
            out, _max_logits, lse, lse_indexer = res
        else:
            out, _max_logits, lse = res
            lse_indexer = None

    if padded_num_heads != actual_num_heads:
        # Reconstruction uses the same strides for saved output and its private destination.
        out = out[:, :actual_num_heads, :].contiguous()
        lse = lse[:, :actual_num_heads]
        if lse_indexer is not None:
            lse_indexer = lse_indexer[:, :actual_num_heads]

    if indexer_topk > 0:
        # When indexer_topk == total TopK, lse_indexer should equal lse but
        # the kernel may not snapshot correctly; fall back to lse.
        if indexer_topk >= TopK:
            return out, lse, lse.clone()
        return out, lse, lse_indexer
    return out, lse, None


def _ensure_dsa_namespace():
    """Lazily import the cudnn-frontend DSA namespace."""
    global _DSA
    if _DSA is not None:
        return
    try:
        from cudnn import DSA as _ns
    except ImportError as e:
        raise ImportError(
            "cudnn-frontend DSA namespace not available. Install with "
            "`pip install nvidia-cudnn-frontend[cutedsl]`."
        ) from e
    _DSA = _ns


def _csa_sparse_attention_backward(
    q: Tensor,
    kv: Tensor,
    out: Tensor,
    d_out: Tensor,
    lse: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
    topk_length: Optional[Tensor],
) -> Tuple[Tensor, Tensor, Tensor]:
    """Run cuDNN sparse-attention backward with FlashMLA-compatible head padding."""
    _ensure_dsa_namespace()

    actual_num_heads = q.size(1)
    padded_num_heads = _get_head_padding(actual_num_heads) if q.is_cuda else actual_num_heads
    if padded_num_heads != actual_num_heads:
        q_padded = q.new_zeros((q.size(0), padded_num_heads, q.size(2)))
        q_padded[:, :actual_num_heads, :] = q
        q = q_padded

        out_padded = out.new_zeros((out.size(0), padded_num_heads, out.size(2)))
        out_padded[:, :actual_num_heads, :] = out
        out = out_padded

        d_out_padded = d_out.new_zeros((d_out.size(0), padded_num_heads, d_out.size(2)))
        d_out_padded[:, :actual_num_heads, :] = d_out
        d_out = d_out_padded

        lse_padded = lse.new_zeros((lse.size(0), padded_num_heads))
        lse_padded[:, :actual_num_heads] = lse
        lse = lse_padded

        attn_sink_padded = attn_sink.new_full((padded_num_heads,), float("-inf"))
        attn_sink_padded[:actual_num_heads] = attn_sink
        attn_sink = attn_sink_padded

    result = _DSA.sparse_attention_backward_wrapper(
        q,
        kv,
        out,
        d_out,
        lse,
        attn_sink,
        topk_idxs,
        softmax_scale=softmax_scale,
        topk_length=topk_length,
    )
    dq, dkv, d_sink = result["dq"], result["dkv"], result["d_sink"]
    if padded_num_heads != actual_num_heads:
        dq = dq[:, :actual_num_heads, :].contiguous()
        d_sink = d_sink[:actual_num_heads].contiguous()
    return dq, dkv, d_sink


def _teacher_lse_chunk_rows(
    num_rows: int, batch: int, heads: int, keys: int, extra_bytes_per_row: int = 0
) -> int:
    """Bound temporary storage used to recompute a teacher LSE."""
    bytes_per_row = max(1, batch) * max(1, heads) * max(1, keys) * 4 + extra_bytes_per_row
    return max(1, min(num_rows, _CSA_TEACHER_LSE_CHUNK_MAX_BYTES // bytes_per_row))


@torch.no_grad()
def _compute_csa_non_compressed_lse(
    query: Tensor, kv_full: Tensor, attn_sink: Tensor, window_indices: Tensor, softmax_scale: float
) -> Tensor:
    """Return the sliding-window-plus-sink LSE in FlashMLA's flat layout."""
    if query.ndim != 3:
        raise ValueError(f"query must have shape [total_q, heads, dim], got {tuple(query.shape)}")
    if kv_full.ndim != 2 or kv_full.shape[1] != query.shape[2]:
        raise ValueError(
            "kv_full must have shape [total_kv, dim] matching query, "
            f"got {tuple(kv_full.shape)} and {tuple(query.shape)}"
        )
    if window_indices.ndim != 2 or window_indices.shape[0] != query.shape[0]:
        raise ValueError(
            "window_indices must have shape [total_q, window], "
            f"got {tuple(window_indices.shape)} for total_q={query.shape[0]}"
        )
    if attn_sink.ndim != 1 or attn_sink.numel() != query.shape[1]:
        raise ValueError(
            f"attn_sink must contain {query.shape[1]} head values, got {tuple(attn_sink.shape)}"
        )
    if not (query.device == kv_full.device == attn_sink.device == window_indices.device):
        raise ValueError("query, kv_full, attn_sink, and window_indices must share a device")
    if kv_full.shape[0] == 0 and window_indices.numel() > 0:
        raise ValueError("window indices cannot address an empty KV tensor")

    total_q, num_heads, head_dim = query.shape
    window_width = window_indices.shape[1]
    gathered_kv_bytes = window_width * head_dim * (kv_full.element_size() + 4)
    query_float_bytes = num_heads * head_dim * 4
    chunk_rows = _teacher_lse_chunk_rows(
        total_q, 1, num_heads, window_width, gathered_kv_bytes + query_float_bytes
    )
    sink = attn_sink.detach().float().view(1, num_heads)
    lse_chunks = []
    for start in range(0, total_q, chunk_rows):
        end = min(start + chunk_rows, total_q)
        indices = window_indices[start:end].to(dtype=torch.int64)
        valid = (indices >= 0) & (indices < kv_full.shape[0])
        if window_width == 0:
            window_lse = torch.full(
                (end - start, num_heads), float("-inf"), device=query.device, dtype=torch.float32
            )
        else:
            safe_indices = indices.clamp(min=0, max=max(kv_full.shape[0] - 1, 0))
            gathered_kv = (
                kv_full.detach()
                .index_select(0, safe_indices.reshape(-1))
                .reshape(end - start, window_width, head_dim)
            )
            window_logits = torch.einsum(
                "rhd,rkd->rhk", query[start:end].detach().float(), gathered_kv.float()
            )
            window_logits = (window_logits * softmax_scale).masked_fill(
                ~valid.unsqueeze(1), float("-inf")
            )
            window_lse = torch.logsumexp(window_logits, dim=-1)
        lse_chunks.append(torch.logaddexp(window_lse, sink))

    if not lse_chunks:
        return torch.empty((0, num_heads), device=query.device, dtype=torch.float32)
    return torch.cat(lse_chunks, dim=0)


@torch.no_grad()
def _compute_dense_csa_teacher_lse(
    query: Tensor,
    compressed_kv: Tensor,
    non_compressed_lse: Tensor,
    softmax_scale: float,
    ratio: int,
) -> Tensor:
    """Add every causally visible compressed key to an SBHD teacher LSE."""
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    if query.ndim != 4:
        raise ValueError(f"query must have shape [batch, seqlen, heads, dim], got {query.shape}")

    batch, seqlen_q, num_heads, head_dim = query.shape
    if compressed_kv.ndim == 4:
        if compressed_kv.shape[2] != 1:
            raise ValueError("CSA dense teacher expects exactly one compressed KV head")
        compressed_kv = compressed_kv.squeeze(2)
    if compressed_kv.ndim != 3 or compressed_kv.shape[0] != batch:
        raise ValueError(
            "compressed_kv must have shape [batch, seqlen_k, dim], "
            f"got {tuple(compressed_kv.shape)}"
        )
    if compressed_kv.shape[2] != head_dim:
        raise ValueError("query and compressed_kv head dimensions must match")
    if tuple(non_compressed_lse.shape) != (batch, seqlen_q, num_heads):
        raise ValueError(
            "non_compressed_lse must have shape "
            f"[{batch}, {seqlen_q}, {num_heads}], got {tuple(non_compressed_lse.shape)}"
        )

    seqlen_k = compressed_kv.shape[1]
    compressed_lse = torch.empty_like(non_compressed_lse, dtype=torch.float32)
    compressed_kv_float = compressed_kv.detach().float()
    key_positions = torch.arange(seqlen_k, device=query.device).view(1, 1, 1, seqlen_k)
    chunk_rows = _teacher_lse_chunk_rows(seqlen_q, batch, num_heads, seqlen_k)
    for start in range(0, seqlen_q, chunk_rows):
        end = min(start + chunk_rows, seqlen_q)
        scores = torch.einsum(
            "bqhd,bkd->bqhk", query[:, start:end].detach().float(), compressed_kv_float
        )
        scores.mul_(softmax_scale)
        visible_keys = torch.div(
            torch.arange(start + 1, end + 1, device=query.device), ratio, rounding_mode="floor"
        ).view(1, end - start, 1, 1)
        scores.masked_fill_(key_positions >= visible_keys, float("-inf"))
        compressed_lse[:, start:end] = torch.logsumexp(scores, dim=-1)
    return torch.logaddexp(non_compressed_lse.detach().float(), compressed_lse)


@torch.no_grad()
def _compute_full_csa_teacher_lse(
    query_bshd: Tensor,
    query_flat: Tensor,
    full_kv_flat: Tensor,
    compressed_kv_bsd: Tensor,
    attn_sink: Tensor,
    window_indices: Tensor,
    softmax_scale: float,
    ratio: int,
) -> Tensor:
    """Compute the full SBHD teacher denominator without an eager production fallback."""
    unsupported_reason = csa_teacher_lse_unsupported_reason(
        query_flat, full_kv_flat, compressed_kv_bsd, attn_sink, window_indices
    )
    if unsupported_reason is not None:
        raise RuntimeError(
            "Fused SBHD CSA dense-teacher training requires the Triton teacher-LSE kernels; "
            f"{unsupported_reason}. Refusing the eager score-matrix fallback because it can OOM "
            "at production sequence lengths."
        )

    batch, seqlen_q = query_bshd.shape[:2]
    return fused_csa_teacher_lse(
        query_flat,
        full_kv_flat,
        compressed_kv_bsd,
        attn_sink,
        window_indices,
        softmax_scale,
        ratio,
        batch_size=batch,
        seqlen_q=seqlen_q,
    )


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------


def local_to_global_flat(local_idxs: Tensor, batch_size: int) -> Tensor:
    """Convert local per-batch indices to global flat indices.

    Follows the convention used by FlashMLA / SparseAttentionBackward:
    flat row order is SBHD ``row[s * B + b]``; global index is
    ``local * B + b`` for valid entries and ``-1`` otherwise.

    Args:
        local_idxs: ``(b, sq, topk)`` int, containing local KV indices or -1.
        batch_size: ``B``.

    Returns:
        ``(sq*b, topk)`` int32.
    """
    b, sq, topk = local_idxs.shape
    assert b == batch_size

    idxs_sb = local_idxs.permute(1, 0, 2).reshape(sq * b, topk)
    valid = idxs_sb >= 0
    batch_ids = torch.arange(sq * b, device=local_idxs.device) % b
    batch_ids_exp = batch_ids.unsqueeze(1).expand_as(idxs_sb)
    idxs_sb = torch.where(valid, idxs_sb * b + batch_ids_exp, idxs_sb)
    return idxs_sb.int()


def _compact_flat_topk_idxs(global_idxs: Tensor) -> Tuple[Tensor, Tensor]:
    """Pack valid global indices into a per-row prefix.

    The returned ``topk_length`` selects that prefix in FlashMLA forward and
    cuDNN DSA backward. Invalid suffix entries remain ``-1`` until forward has
    consumed them; callers may then replace the ignored suffix with a safe
    non-negative placeholder before backward.
    """
    if global_idxs.ndim != 2:
        raise ValueError(f"global_idxs must be 2-D (rows, topk), got {tuple(global_idxs.shape)}")

    if global_idxs.is_cuda:
        _ensure_dsa_namespace()
        result = _DSA.compactify_wrapper(global_idxs)
        compact_idxs, topk_length = result["indices"], result["topk_length"]
    else:
        valid_mask = global_idxs >= 0
        sorted_indices = valid_mask.int().argsort(dim=-1, descending=True, stable=True)
        compact_idxs = global_idxs.gather(-1, sorted_indices)
        topk_length = valid_mask.sum(dim=-1).int()

    return compact_idxs.int().contiguous(), topk_length.int().contiguous()


def build_flat_topk_idxs(
    *idx_groups: Tensor, batch_size: int, compact: bool = False
) -> Tuple[Tensor, Optional[Tensor]]:
    """Combine local per-batch index groups and convert to flat global form.

    Each *idx_group* is ``(b, sq, topk_i)`` with local per-batch KV indices
    (already in ``kv_full`` index space, i.e. with any compressed-position
    offset applied). ``-1`` marks invalid positions.

    Args:
        *idx_groups: one or more ``(b, sq, topk_i)`` int tensors.
        batch_size: ``B``.
        compact: if True, pack valid entries to the front of each row and
            additionally return ``topk_length``; if False, leave as-is and
            return ``None``.

    Returns:
        ``(topk_idxs, topk_length)`` where
        ``topk_idxs`` is ``(sq*b, total_topk)`` int32 (flat global) and
        ``topk_length`` is ``(sq*b,)`` int32 when ``compact``, else ``None``.
    """
    combined = torch.cat(idx_groups, dim=-1)  # (b, sq, total_topk)
    # Globalize first, compact second. Both ops are element-wise + (-1)-preserving,
    # so swapping the order is a no-op for correctness; the win is that the
    # global indices come out already in (sq*b, total_topk) flat layout, which is
    # exactly the row order the cuDNN compactify kernel returns its per-row
    # ``length`` in — no extra permute on the length tensor.
    global_idxs = local_to_global_flat(combined, batch_size)

    topk_length_flat = None
    if compact:
        global_idxs, topk_length_flat = _compact_flat_topk_idxs(global_idxs)

    return global_idxs, topk_length_flat


# ---------------------------------------------------------------------------
# Path A + Path C step 2: differentiable sparse attention
# ---------------------------------------------------------------------------


class CSASparseAttnFunc(torch.autograd.Function):
    """Sparse attention fwd + bwd on flat tensors.

    Forward uses :mod:`flash_mla`; backward uses cuDNN Frontend's
    :attr:`cudnn.DSA.sparse_attention_backward_wrapper`.
    """

    @staticmethod
    def forward(
        ctx,
        q: Tensor,  # (total_sq, H, D) bf16
        kv: Tensor,  # (total_skv, D) bf16
        attn_sink: Tensor,  # (H,) f32
        topk_idxs: Tensor,  # (total_sq, TopK) int32 global
        topk_length: Optional[Tensor],  # (total_sq,) int32 or None
        softmax_scale: float,
        indexer_topk: int,
        out_rope: Optional[OutputRopeParams] = None,
    ) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """Run FlashMLA sparse-attention forward and save tensors for backward."""
        out, lse, lse_indexer = _csa_fwd_flash_mla(
            q,
            kv,
            topk_idxs,
            softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            indexer_topk=indexer_topk,
        )

        if out_rope is not None:
            out_rope.apply_(out)
        ctx.out_rope = out_rope
        ctx.num_forward_inputs = len(ctx.needs_input_grad)
        ctx.save_for_backward(q, kv, attn_sink, topk_idxs, out, lse)
        ctx.softmax_scale = softmax_scale
        ctx.topk_length = topk_length
        return out, lse, lse_indexer

    @staticmethod
    def backward(ctx, dO, d_lse, d_lse_indexer):
        """Compute sparse-attention backward via cuDNN DSA wrapper."""
        q, kv, attn_sink, topk_idxs, out, lse = ctx.saved_tensors
        out, dO = undo_output_rope_for_backward(ctx.out_rope, out, dO)
        dq, dkv, d_sink = _csa_sparse_attention_backward(
            q, kv, out, dO, lse, attn_sink, topk_idxs, ctx.softmax_scale, ctx.topk_length
        )
        return (dq, dkv, d_sink, None, None, None, None, None)[: ctx.num_forward_inputs]


def csa_sparse_attn(
    query: Tensor,
    kv: Tensor,
    attn_sink: Tensor,
    topk_idxs: Tensor,
    softmax_scale: float,
    topk_length: Optional[Tensor] = None,
    indexer_topk: int = 0,
    out_rope: Optional[OutputRopeParams] = None,
) -> Tensor:
    """Sparse attention (Path A / Path C step 2).

    Args:
        query: ``(sq, b, np, d)`` bf16 SBHD.
        kv:    ``(skv, b, d)`` bf16 SBD (K=V).
        attn_sink: ``(np,)`` f32.
        topk_idxs: ``(sq*b, topk)`` int32 — **flat global** indices produced
            by :func:`build_flat_topk_idxs`.
        softmax_scale: scalar float.
        topk_length: ``(sq*b,)`` int32 — optional compact fast-path. Must be
            ``None`` when ``indexer_topk > 0`` (FlashMLA constraint).
        indexer_topk: int; ``0`` for Paths A/C, positive for Path B to enable
            FlashMLA's ``lse_indexer`` output.

    Returns:
        ``(sq, b, np * d_v)`` bf16 output.
    """
    sq, b, np_, d = query.shape
    skv = kv.shape[0]

    q_flat = query.reshape(sq * b, np_, d)
    kv_flat = kv.reshape(skv * b, d)

    out_flat, _lse, _lse_indexer = CSASparseAttnFunc.apply(
        q_flat, kv_flat, attn_sink, topk_idxs, topk_length, softmax_scale, indexer_topk, out_rope
    )

    d_v = out_flat.shape[-1]
    return out_flat.reshape(sq, b, np_, d_v).reshape(sq, b, np_ * d_v)


# ---------------------------------------------------------------------------
# Path C inference: indexer scoring + top-K
# ---------------------------------------------------------------------------


def batch_of_row(cu_seqlens_q: Tensor, total_q: Optional[int] = None) -> Tensor:
    """For a THD-packed query of length ``total_q``, return a ``(total_q,)``
    int64 tensor where entry ``i`` is the index of the segment that owns
    query row ``i`` (i.e. the unique ``b`` with
    ``cu_seqlens_q[b] <= i < cu_seqlens_q[b+1]``).

    When ``total_q`` exceeds ``cu_seqlens_q[-1]`` (e.g. after
    ``pad_thd_for_cuda_graph`` pads token tensors to a static capacity),
    orphan rows are clamped to the last segment so the returned indices
    are always in ``[0, B-1]`` and never cause OOB on per-segment arrays.

    Used by every helper that needs to translate between per-row indices
    and per-segment cumulative tensors.

    Args:
        cu_seqlens_q: ``(B+1,)`` int — cumulative Q lengths.
        total_q: optional row count override; defaults to
            ``int(cu_seqlens_q[-1].item())`` (forces a GPU→CPU sync).

    Returns:
        ``(total_q,)`` int64.
    """
    if total_q is None:
        total_q = int(cu_seqlens_q[-1].item())
    num_sequences = cu_seqlens_q.shape[0] - 1
    row_idx = torch.arange(total_q, device=cu_seqlens_q.device, dtype=torch.int64)
    return torch.bucketize(row_idx, cu_seqlens_q[1:], right=True).clamp(
        max=max(num_sequences - 1, 0)
    )


@torch.compile
def build_thd_compact_k_layout(
    cu_seqlens_q: Tensor, cu_seqlens_k: Tensor, total_k_rows: int, ratio: int
) -> Tuple[Tensor, Tensor]:
    """Build compact-THD K metadata and a physical-to-logical row map.

    The compact wrapper requires ``cu_seqlens_k[-1] == k.shape[0]`` and
    ``seqlen_q[b] <= seqlen_k[b] * ratio`` for every packed segment. A
    floor-compressed sequence violates the latter whenever it has a tail.
    Insert one zero-valued row after every real K segment and distribute any
    fixed-capacity K tail across those segments. The compact causal mask can
    never expose these appended rows, so returned local K ids are unchanged.

    ``cu_seqlens_q`` may contain one additional synthetic padding segment, as
    used by the CP path. Its K rows consume the corresponding fixed-capacity
    tail instead of being assigned to a real sequence.
    """
    num_sequences = cu_seqlens_k.shape[0] - 1
    zero = torch.zeros((1,), dtype=cu_seqlens_k.dtype, device=cu_seqlens_k.device)
    valid_k_lens = cu_seqlens_k[1:] - cu_seqlens_k[:-1]

    padding_q = (cu_seqlens_q[-1] - cu_seqlens_q[num_sequences]).clamp_min(0)
    padding_k = torch.div(padding_q + int(ratio) - 1, int(ratio), rounding_mode="floor")
    capacity_gap = (int(total_k_rows) - cu_seqlens_k[-1]).clamp_min(0)
    # The static compressed capacity reserves enough rows for a synthetic Q
    # segment. All remaining capacity can be spread over real segments.
    remaining_extra = (capacity_gap - padding_k).clamp_min(0)
    sequence_ids = torch.arange(num_sequences, dtype=cu_seqlens_k.dtype, device=cu_seqlens_k.device)
    base_extra = torch.div(remaining_extra, num_sequences, rounding_mode="floor")
    extra_remainder = remaining_extra - base_extra * num_sequences
    extra_per_sequence = base_extra + (sequence_ids < extra_remainder).to(cu_seqlens_k.dtype)

    kernel_k_lens = valid_k_lens + 1 + extra_per_sequence
    kernel_k_prefix = torch.cumsum(kernel_k_lens, dim=0, dtype=torch.int32)
    if cu_seqlens_q.shape[0] == cu_seqlens_k.shape[0]:
        compact_cu_seqlens_k = torch.cat((zero, kernel_k_prefix))
    else:
        compact_cu_seqlens_k = torch.cat(
            (zero, kernel_k_prefix, (kernel_k_prefix[-1] + padding_k).view(1))
        )

    kernel_rows = torch.arange(
        int(total_k_rows) + num_sequences, dtype=cu_seqlens_k.dtype, device=cu_seqlens_k.device
    )
    # Avoid ``torch.bucketize`` here: ``torch.compile`` can miscompile CUDA
    # bucketize when the boundaries are produced inside the same graph.
    kernel_sequence_ids = (
        (kernel_rows.unsqueeze(1) >= compact_cu_seqlens_k[1:].unsqueeze(0))
        .sum(dim=1, dtype=torch.int64)
        .clamp_max(num_sequences)
    )
    safe_sequence_ids = kernel_sequence_ids.clamp_max(num_sequences - 1)
    kernel_positions = kernel_rows - compact_cu_seqlens_k[kernel_sequence_ids]
    valid_source = (kernel_sequence_ids < num_sequences) & (
        kernel_positions < valid_k_lens[safe_sequence_ids]
    )
    source_rows = cu_seqlens_k[safe_sequence_ids] + kernel_positions
    source_row_map = torch.where(
        valid_source, source_rows, torch.full_like(source_rows, int(total_k_rows))
    ).to(torch.int64)
    return compact_cu_seqlens_k, source_row_map


@torch.compile
def pack_thd_compact_k(k: Tensor, source_row_map: Tensor) -> Tensor:
    """Pack THD K with zero-valued rows that remain causally unreachable."""
    k_with_padding = torch.cat((k, torch.zeros_like(k[:1])))
    return torch.index_select(k_with_padding, 0, source_row_map)


def _indexer_topk_core(
    q: Tensor,
    k: Tensor,
    w: Tensor,
    topk: int,
    ratio: int = 4,
    *,
    cu_seqlens_q: Optional[Tensor] = None,
    cu_seqlens_kv: Optional[Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
    q_causal_offsets: Optional[Tensor] = None,
    use_compact: bool = False,
    return_softmax: bool = False,
    compact_workspace: BSHDCompactIndexerWorkspace | THDCompactIndexerWorkspace | None = None,
    precision: str = "bf16",
    deterministic: bool = False,
) -> Tuple[Tensor, Tensor, Optional[Tensor], Optional[Tensor]]:
    """Layout-agnostic core for :func:`indexer_topk`.

    Wraps cuDNN Frontend's CuTe-DSL indexer-forward kernels. On SM10x,
    ``use_compact=True`` selects the combined forward + Top-K wrapper when it
    is available. Otherwise this falls back to the existing forward → per-row
    valid lengths → radix Top-K pipeline. Compact BSHD and THD CUDA-graph
    capture requires a layout-matching workspace prepared during eager warmup.

    BSHD layout (``cu_seqlens_q is None``):
        q: ``(b, sq, idx_nh, idx_hd)`` bf16, C-contiguous.
        k: ``(b, sk, idx_hd)`` bf16, C-contiguous.
        w: ``(b, sq, idx_nh)`` bf16, C-contiguous, **already
           ``indexer_softmax_scale``-scaled by the caller**.
        Returns local ``topk_indices`` and ``topk_length``.  The third return
        is the dense score tensor for the fallback path (otherwise ``None``);
        the fourth is the compact kernel's Top-K softmax when requested
        (otherwise ``None``).

    THD packed layout (``cu_seqlens_q is not None``):
        q: ``(total_q, idx_nh, idx_hd)`` bf16.
        k: ``(total_k, idx_hd)`` bf16.
        w: ``(total_q, idx_nh)`` bf16, already scaled.
        cu_seqlens_q/kv, max_seqlen_q/kv: standard packed args.
        The first two returns are ``topk_indices (total_q, topk)`` and
        ``topk_length (total_q,)``.  Indices are per-batch LOCAL ids in
        ``[0, seqlen_kv[batch])``; use :func:`local_to_global_flat` (with
        ``cu_seqlens_q/kv``) to promote them to flat-global ids.

    Two internal entry points besides :func:`indexer_topk`:

    * Path B's ``FusedCSAIndexerSparseAttnFunc.forward`` calls this directly
      so the SBHD→BSHD permute can be performed once and reused across
      the indexer forward and the score-recompute backward kernels.
    """
    if precision not in ("bf16", "mxfp8"):
        raise ValueError(f"Unsupported DSA indexer precision: {precision!r}")
    if precision == "mxfp8" and not use_compact:
        raise ValueError("MXFP8 indexer precision requires the compact forward + Top-K path")

    is_thd = cu_seqlens_q is not None
    device = q.device

    # ---------------- Layout-specific input prep ------------------------
    if is_thd:
        if q.ndim != 3:
            raise ValueError(f"THD q must be (total_q, idx_nh, idx_hd), got {q.shape}")
        if k.ndim != 2:
            raise ValueError(f"THD k must be (total_k, idx_hd), got {k.shape}")
        if w.ndim != 2:
            raise ValueError(f"THD w must be (total_q, idx_nh), got {w.shape}")
        if max_seqlen_kv == 0 or k.shape[0] == 0:
            raise ValueError("indexer_topk requires at least one K row.")
    elif k.shape[1] == 0:
        raise ValueError("indexer_topk requires at least one K row.")

    if precision == "mxfp8" and (
        q.shape[-2:] != (64, 128) or k.shape[-1] != 128 or w.shape[-1] != 64
    ):
        raise ValueError(
            "MXFP8 compact indexer requires 64 Q heads, head_dim=128, one K head, and 64 weights"
        )

    _ensure_dsa_namespace()

    # Symbol detection preserves compatibility with cuDNN Frontend versions
    # that do not expose the compact forward + Top-K wrapper.
    try:
        compact_wrapper = getattr(_DSA, "indexer_forward_top_k_wrapper", None)
    except (AttributeError, ImportError):
        compact_wrapper = None
    compact_available = (
        use_compact
        and (precision != "mxfp8" or (HAVE_TE_MXFP8 and HAVE_TRITON))
        and callable(compact_wrapper)
        and all(t.dtype == torch.bfloat16 for t in (q, k, w))
        and torch.cuda.get_device_capability(device)[0] >= 10
    )
    if precision == "mxfp8" and not compact_available:
        raise RuntimeError(
            "MXFP8 compact indexer requires Transformer Engine MXFP8, Triton, a cuDNN "
            "Frontend compact wrapper with MXFP8 support, BF16 source tensors, and SM100+"
        )
    if precision == "bf16" and use_compact and not compact_available:
        warnings.warn(
            "Compact indexer forward + Top-K was requested but is unavailable; "
            "falling back to dense indexer forward + standalone Top-K.",
            RuntimeWarning,
            stacklevel=2,
        )
    capturing = compact_available and torch.cuda.is_current_stream_capturing()
    if compact_available and capturing and compact_workspace is None:
        layout = "THD" if is_thd else "BSHD"
        raise ValueError(
            f"{layout} compact CUDA graph capture requires a preallocated compact_workspace. "
            "Prepare it during eager warmup before capture."
        )

    if compact_available:
        compact_kwargs = dict(
            ratio=ratio,
            precision=precision,
            return_softmax=return_softmax,
            topk_indices_global=False,
            deterministic=deterministic,
        )
        if is_thd:
            if compact_workspace is not None:
                if not isinstance(compact_workspace, THDCompactIndexerWorkspace):
                    raise ValueError("THD compact dispatch requires a THDCompactIndexerWorkspace")
                compact_workspace.validate(
                    q=q,
                    k=k,
                    topk=topk,
                    ratio=ratio,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_kv,
                    max_seqlen_q=int(max_seqlen_q),
                    max_seqlen_k=int(max_seqlen_kv),
                    q_causal_offsets=q_causal_offsets,
                    return_softmax=return_softmax,
                    precision=precision,
                )
                _refresh_thd_compact_cand_batch_offsets(
                    compact_workspace.cand_batch_offsets, cu_seqlens_q, ratio, q_causal_offsets
                )
            compact_kwargs.update(
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_kv,
                max_seqlen_q=int(max_seqlen_q),
                max_seqlen_k=int(max_seqlen_kv),
            )
            if compact_workspace is not None:
                compact_kwargs.update(
                    cand_buffer=_allocate_compact_candidate_buffer(
                        compact_workspace.cand_buffer_numel, device
                    ),
                    cand_batch_offsets=compact_workspace.cand_batch_offsets,
                )
                compact_kwargs.update(
                    _allocate_compact_output_buffers((q.shape[0], topk), device, return_softmax)
                )
            if q_causal_offsets is not None:
                compact_kwargs["q_causal_offsets"] = q_causal_offsets
        elif compact_workspace is not None:
            if not isinstance(compact_workspace, BSHDCompactIndexerWorkspace):
                raise ValueError("BSHD compact dispatch requires a BSHDCompactIndexerWorkspace")
            compact_workspace.validate(
                q=q, k=k, topk=topk, ratio=ratio, return_softmax=return_softmax, precision=precision
            )
            compact_kwargs.update(
                cand_buffer=_allocate_compact_candidate_buffer(
                    compact_workspace.cand_buffer_numel, device
                ),
                microbatch_rows=0,
            )
            compact_kwargs.update(
                _allocate_compact_output_buffers(
                    (q.shape[0], q.shape[1], topk), device, return_softmax
                )
            )

        kernel_q, kernel_k = q, k
        if precision == "mxfp8":
            mxfp8_workspace = compact_workspace.mxfp8 if compact_workspace is not None else None
            cu_seqlens_q_scale_padded = None
            cu_seqlens_k_scale_padded = None
            if is_thd:
                if mxfp8_workspace is not None:
                    cu_seqlens_q_scale_padded = mxfp8_workspace.cu_seqlens_q_scale_padded
                    cu_seqlens_k_scale_padded = mxfp8_workspace.cu_seqlens_k_scale_padded
                    assert cu_seqlens_q_scale_padded is not None
                    assert cu_seqlens_k_scale_padded is not None
                    refresh_indexer_mxfp8_scale_cu_seqlens(
                        cu_seqlens_q_scale_padded, cu_seqlens_q, q.shape[1]
                    )
                    refresh_indexer_mxfp8_scale_cu_seqlens(
                        cu_seqlens_k_scale_padded, cu_seqlens_kv, 1
                    )
                else:
                    cu_seqlens_q_scale_padded = make_indexer_mxfp8_scale_cu_seqlens(
                        cu_seqlens_q, q.shape[1]
                    )
                    cu_seqlens_k_scale_padded = make_indexer_mxfp8_scale_cu_seqlens(
                        cu_seqlens_kv, 1
                    )

            kernel_q, q_scale = quantize_indexer_mxfp8(
                q,
                cu_seqlens=cu_seqlens_q,
                cu_seqlens_scale_padded=cu_seqlens_q_scale_padded,
                buffers=(mxfp8_workspace.q_buffers if mxfp8_workspace is not None else None),
                out_scale=(mxfp8_workspace.q_scale if mxfp8_workspace is not None else None),
            )
            kernel_k, k_scale = quantize_indexer_mxfp8(
                k,
                cu_seqlens=cu_seqlens_kv,
                cu_seqlens_scale_padded=cu_seqlens_k_scale_padded,
                buffers=(mxfp8_workspace.k_buffers if mxfp8_workspace is not None else None),
                out_scale=(mxfp8_workspace.k_scale if mxfp8_workspace is not None else None),
            )
            compact_kwargs.update(q_scale=q_scale, k_scale=k_scale, sf_vec_size=32)
            if is_thd:
                compact_kwargs.update(
                    cu_seqlens_q_scale_padded=cu_seqlens_q_scale_padded,
                    cu_seqlens_k_scale_padded=cu_seqlens_k_scale_padded,
                )

        if is_thd:
            compact_result = compact_wrapper(
                kernel_q, kernel_k.unsqueeze(1), w, top_k=topk, **compact_kwargs
            )
        else:
            compact_result = compact_wrapper(
                kernel_q, kernel_k.unsqueeze(2), w, top_k=topk, **compact_kwargs
            )
        if compact_workspace is not None:
            del compact_kwargs["cand_buffer"]

        topk_indices = compact_result["indices"]
        compact_logits = compact_result["logits"]
        compact_softmax = compact_result["softmax"] if return_softmax else None
        if compact_workspace is not None:
            returned_buffers = (
                ("indices", topk_indices, compact_kwargs["out_indices"]),
                ("logits", compact_logits, compact_kwargs["out_logits"]),
            )
            if return_softmax:
                returned_buffers += (("softmax", compact_softmax, compact_kwargs["softmax_out"]),)
            for name, actual, expected in returned_buffers:
                if actual.data_ptr() != expected.data_ptr():
                    layout = "THD" if is_thd else "BSHD"
                    raise RuntimeError(
                        f"cuDNN compact {layout} {name} did not alias "
                        "the dispatch-local output buffer"
                    )
            for output_name in ("out_indices", "out_logits", "softmax_out"):
                compact_kwargs.pop(output_name, None)
            del returned_buffers, actual, expected
        del compact_logits, compact_result

        topk_indices = topk_indices.int()
        topk_length = (topk_indices >= 0).sum(dim=-1).int()
        if is_thd:
            return topk_indices, topk_length, None, compact_softmax
        b, sq = q.shape[:2]
        return (topk_indices.view(b, sq, topk), topk_length.view(b, sq), None, compact_softmax)

    if not is_thd:
        indices, lengths, scores = _indexer_topk_bshd(q, k, w, topk, ratio)
        return indices, lengths, scores, None

    # Kernel wants k as 3-D ``(total_k, h_kv, idx_hd)``.
    forward_kwargs = dict(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_kv,
        max_seqlen_q=int(max_seqlen_q),
        max_seqlen_k=int(max_seqlen_kv),
    )
    if q_causal_offsets is not None:
        forward_kwargs["q_causal_offsets"] = q_causal_offsets
    scores = _DSA.indexer_forward_wrapper(q, k.unsqueeze(1), w, ratio=ratio, **forward_kwargs)[
        "scores"
    ]  # (total_q, max_seqlen_kv) fp32, -inf on masked positions
    # Defensive contiguify (wrapper may return a stride-padded slice).
    scores_flat = scores.contiguous()
    sk = int(max_seqlen_kv)
    total_q = q.shape[0]

    row_idx = torch.arange(total_q, device=device, dtype=torch.int32)
    row_batch_ids = batch_of_row(cu_seqlens_q, total_q=total_q)
    row_valid = row_idx < cu_seqlens_q[-1]
    pos_in_seq = row_idx - cu_seqlens_q[row_batch_ids]
    if q_causal_offsets is not None:
        pos_in_seq = pos_in_seq + q_causal_offsets[row_batch_ids]
    pos_in_seq = torch.where(row_valid, pos_in_seq, torch.zeros_like(pos_in_seq))
    seqlen_kv_per_row = (cu_seqlens_kv[1:] - cu_seqlens_kv[:-1])[row_batch_ids]
    seq_lens = ((pos_in_seq + 1) // ratio).clamp(max=seqlen_kv_per_row).to(torch.int32).contiguous()
    seq_lens = torch.where(row_valid, seq_lens, torch.zeros_like(seq_lens))

    # ---------------- Shared: radix top-K + pad-to-topk -----------------
    topk_k = min(topk, sk)
    tk_result = _DSA.indexer_top_k_wrapper(
        scores_flat, seq_lens, top_k=topk_k, next_n=1, return_val=False
    )
    topk_indices = tk_result["indices"]  # (total_q, topk_k) int32

    if topk_k < topk:
        pad = torch.full((total_q, topk - topk_k), -1, dtype=torch.int32, device=device)
        topk_indices = torch.cat([topk_indices, pad], dim=-1)

    row_valid = (topk_indices >= 0) & (topk_indices < seq_lens.unsqueeze(1))
    topk_indices = topk_indices.masked_fill(~row_valid, -1)
    safe_topk = topk_indices.clamp(min=0, max=sk - 1).to(torch.long)
    selected_scores = torch.gather(scores_flat, dim=-1, index=safe_topk)
    selected_valid = (topk_indices >= 0) & (topk_indices < sk) & torch.isfinite(selected_scores)
    topk_indices = topk_indices.masked_fill(~selected_valid, -1)
    topk_length = (topk_indices >= 0).sum(dim=-1).int()

    return topk_indices.int(), topk_length, scores, None


def _indexer_topk_bshd(
    q_bshd: Tensor, k_bsd: Tensor, w_bsh: Tensor, topk: int, ratio: int = 4
) -> Tuple[Tensor, Tensor, Tensor]:
    """BSHD-layout core for :func:`indexer_topk`.

    Internal entry point used by both the public SBHD wrapper and Path B's
    ``FusedCSAIndexerSparseAttnFunc.forward`` so the SBHD→BSHD permute can be
    performed once at the call site and reused across both the indexer
    forward and the score-backward kernels (predict / target).

    Args:
        q_bshd: ``(b, sq, idx_nh, idx_hd)`` bf16, C-contiguous.
        k_bsd:  ``(b, sk, idx_hd)`` bf16, C-contiguous.
        w_bsh:  ``(b, sq, idx_nh)`` bf16, C-contiguous, **already
            ``indexer_softmax_scale``-scaled** by the caller.
        topk:   number of top-K indices to return per query.
        ratio:  compression ratio for the kernel's causal mask.

    Returns:
        ``(topk_indices, topk_length, scores)`` where:

        * ``topk_indices``: ``(b, sq, topk)`` int32, invalid slots ``-1``.
        * ``topk_length``:  ``(b, sq)`` int32, per-row valid count.
        * ``scores``: ``(b, sq, sk)`` fp32, raw scores from
          :attr:`cudnn.DSA.indexer_forward_wrapper` with ``-inf`` on
          causally-masked positions.
    """
    _ensure_dsa_namespace()

    b, sq, _idx_nh, _idx_hd = q_bshd.shape
    sk = k_bsd.shape[1]
    device = q_bshd.device
    if sk == 0:
        raise ValueError("indexer_topk requires at least one K row.")

    k_bshd = k_bsd.unsqueeze(2)  # (b, sk, 1, idx_hd)

    # DSA's _indexer_topk_from_score_chunks / _indexer_top_k_wrapper_chunked
    # in dsa_cudnn_kernels.py (#5099) bound score and Top-K scratch storage.
    # Keep the single-call path here. If profiling identifies this workspace
    # as an end-to-end memory peak, add ratio-aware fused query chunking.
    scores = _DSA.indexer_forward_wrapper(q_bshd, k_bshd, w_bsh, ratio=ratio)[
        "scores"
    ]  # (b, sq, sk) fp32, -inf on masked positions

    # Top-K selection via the TRT-LLM CuTe-DSL radix kernel.
    n_rows = b * sq
    scores_flat = scores.reshape(n_rows, sk).contiguous()
    q_idx = torch.arange(sq, device=device)
    valid_per_q = ((q_idx + 1) // ratio).clamp(max=sk).to(torch.int32)  # (sq,)
    seq_lens = valid_per_q.repeat(b)  # (b*sq,), row-major over (b, sq)

    topk_k = min(topk, sk)
    tk_result = _DSA.indexer_top_k_wrapper(
        scores_flat, seq_lens, top_k=topk_k, next_n=1, return_val=False
    )
    topk_indices = tk_result["indices"].view(b, sq, topk_k)

    if topk_k < topk:
        pad = torch.full((b, sq, topk - topk_k), -1, dtype=torch.int32, device=device)
        topk_indices = torch.cat([topk_indices, pad], dim=-1)

    topk_length = (topk_indices >= 0).sum(dim=-1).int()  # (b, sq)
    return topk_indices.int(), topk_length, scores


def _sbhd_to_bshd_indexer_inputs(
    q_indexer: Tensor, k_indexer: Tensor, weights: Tensor, indexer_softmax_scale: float
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Permute the indexer inputs SBHD→BSHD once, returning both the raw
    BSHD weights and (when needed) a separate scaled copy.

    The ``relu(c·x) = c·relu(x)`` trick lets us push the indexer softmax
    scale onto ``W`` (``(B, S_q, H)``, small) instead of the score tensor
    (``(B, S_q, S_k)``, big). The raw ``w_bsh`` is preserved for the
    backward GEMM path, which takes ``sm_scale`` directly. When
    ``indexer_softmax_scale == 1.0`` the two views alias each other.

    Returns ``(q_bshd, k_bsd, w_bsh, w_bsh_scaled)``.
    """
    q_bshd = q_indexer.permute(1, 0, 2, 3).contiguous()
    k_bsd = k_indexer.permute(1, 0, 2).contiguous()
    w_bsh = weights.permute(1, 0, 2).contiguous()

    if indexer_softmax_scale != 1.0:
        w_bsh_scaled = (w_bsh.float() * indexer_softmax_scale).to(w_bsh.dtype)
    else:
        w_bsh_scaled = w_bsh

    return q_bshd, k_bsd, w_bsh, w_bsh_scaled


def indexer_topk(
    q_indexer: Tensor,
    k_indexer: Tensor,
    weights: Tensor,
    topk: int,
    ratio: int = 4,
    indexer_softmax_scale: float = 1.0,
    *,
    cu_seqlens_q: Optional[Tensor] = None,
    cu_seqlens_kv: Optional[Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_kv: Optional[int] = None,
    q_causal_offsets: Optional[Tensor] = None,
    compact_workspace: BSHDCompactIndexerWorkspace | THDCompactIndexerWorkspace | None = None,
    precision: str = "bf16",
    deterministic: bool = False,
    return_softmax: bool = False,
) -> Tuple[Tensor, Tensor] | Tuple[Tensor, Tensor, Optional[Tensor]]:
    """Score + top-K selection for inference (no KL loss, no backward).

    Uses cuDNN Frontend's combined forward + Top-K kernel on SM10x when
    available, and otherwise falls back to the dense indexer forward followed
    by the standalone radix Top-K kernel.

    Args:
        q_indexer: SBHD ``(sq, b, idx_nh, idx_hd)`` /
                   THD ``(total_q, idx_nh, idx_hd)`` bf16.
        k_indexer: SBHD ``(sk, b, idx_hd)`` / THD ``(total_k, idx_hd)`` bf16.
        weights:   SBHD ``(sq, b, idx_nh)`` / THD ``(total_q, idx_nh)``
            bf16 — raw (unscaled) weights.
        topk: number of top-K indices to select.
        ratio: compression ratio for the causal mask.
        indexer_softmax_scale: scale applied to the indexer ``Q @ K^T``
            scores (typically ``idx_hd ** -0.5``). Default ``1.0`` means
            weights are treated as already-scaled.
        cu_seqlens_q: THD only — ``(B+1,)`` int32 CUDA cumulative Q lens.
        cu_seqlens_kv: THD only — ``(B+1,)`` int32 CUDA cumulative KV lens.
        max_seqlen_q: THD only — per-batch max Q length.
        max_seqlen_kv: THD only — per-batch max KV length.
        q_causal_offsets: THD only — optional ``(B,)`` int32 CUDA tensor. Entry
            ``b`` is the sequence-relative position of that segment's first Q.
        compact_workspace: caller-owned sizing metadata and optional MXFP8
            storage prepared during eager warmup. Candidate scratch and compact
            outputs are allocated by each dispatch. A matching workspace is
            required while capturing the compact path.
        deterministic: resolve exact-value ties at the K-th boundary toward
            the smallest local KV indices. The output slot order remains
            unspecified.
        return_softmax: also return the compact kernel's Top-K softmax. The
            third return is ``None`` when compact dispatch is unavailable.

    Returns:
        SBHD: ``(topk_indices (b, sq, topk),  topk_length (b, sq))`` int32
              — per-batch LOCAL ids into ``k_indexer`` (``-1`` invalid).
        THD:  ``(topk_indices (total_q, topk), topk_length (total_q,))``
              int32 — per-batch LOCAL ids in ``[0, seqlen_kv[batch])``.
    """
    is_thd = cu_seqlens_q is not None
    if is_thd and (cu_seqlens_kv is None or max_seqlen_q is None or max_seqlen_kv is None):
        raise ValueError(
            "indexer_topk THD mode requires cu_seqlens_q, cu_seqlens_kv, "
            "max_seqlen_q, and max_seqlen_kv to all be supplied."
        )
    if not is_thd and q_causal_offsets is not None:
        raise ValueError("q_causal_offsets is only supported in THD mode.")

    # ``indexer_softmax_scale`` is applied via the
    # ``relu(c·x) = c·relu(x)`` trick (the cudnn kernel does the relu),
    # so we push the scale onto the weights tensor (small) instead of the
    # score tensor (big). This is uniform across SBHD and THD; in SBHD
    # the subsequent permute carries the scaled values into BSHD order.
    if indexer_softmax_scale != 1.0:
        weights = (weights.float() * indexer_softmax_scale).to(weights.dtype)

    if is_thd:
        q, k, w = q_indexer, k_indexer, weights
    else:
        # SBHD → BSHD permute (one-shot copy each).
        q = q_indexer.permute(1, 0, 2, 3).contiguous()
        k = k_indexer.permute(1, 0, 2).contiguous()
        w = weights.permute(1, 0, 2).contiguous()

    topk_indices, topk_length, _, compact_softmax = _indexer_topk_core(
        q,
        k,
        w,
        topk=topk,
        ratio=ratio,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        max_seqlen_q=int(max_seqlen_q) if max_seqlen_q is not None else None,
        max_seqlen_kv=int(max_seqlen_kv) if max_seqlen_kv is not None else None,
        q_causal_offsets=q_causal_offsets,
        use_compact=True,
        return_softmax=return_softmax,
        compact_workspace=compact_workspace,
        precision=precision,
        deterministic=deterministic,
    )
    if return_softmax:
        return topk_indices, topk_length, compact_softmax
    return topk_indices, topk_length


# ---------------------------------------------------------------------------
# Path B: fused indexer + sparse attention (training)
# ---------------------------------------------------------------------------


_CLIP_PROB_MIN = torch.finfo(torch.float32).tiny  # kept compatible w/ cudnn kernel


def _compute_indexer_predict(
    q_indexer_bshd: Tensor,
    k_indexer_bsd: Tensor,
    weights_bsh: Tensor,
    topk_indices: Tensor,
    qhead_per_kv_head: int,
) -> Tensor:
    """Compute ``predict`` distribution (softmax over top-K of indexer scores).

    Wraps :attr:`cudnn.DSA.sparse_indexer_score_recompute_wrapper`.

    Args:
        q_indexer_bshd: ``(B, S_q, H_q, D)`` bf16.
        k_indexer_bsd:  ``(B, S_k, D)`` bf16.
        weights_bsh:    ``(B, S_q, H_q)`` bf16.
        topk_indices:   ``(B, S_q, topk)`` int32.
        qhead_per_kv_head: ``H_q`` (MQA).

    Returns:
        predict: ``(B, S_q, topk)`` fp32, softmax over the top-K axis.
    """
    _ensure_dsa_namespace()
    result = _DSA.sparse_indexer_score_recompute_wrapper(
        q_indexer_bshd,
        k_indexer_bsd,
        weights_bsh,
        topk_indices,
        qhead_per_kv_head=qhead_per_kv_head,
    )
    return result["predict"]


def _compute_attn_target(
    q_attn_bshd: Tensor,
    k_attn_bsd: Tensor,
    lse: Tensor,
    topk_indices: Tensor,
    softmax_scale: float,
    qhead_per_kv_head: int,
) -> Tensor:
    """Compute ``target`` distribution (L1-normalised head-sum softmax).

    Wraps :attr:`cudnn.DSA.sparse_attn_score_recompute_wrapper`.

    Shapes match :func:`_compute_indexer_predict`; ``lse`` is
    ``(B, S_q, H_q)`` FP32 (comes from the attention forward pass).
    """
    q_attn_bshd, lse, qhead_per_kv_head = _pad_attn_target_heads(q_attn_bshd, lse)
    _ensure_dsa_namespace()
    result = _DSA.sparse_attn_score_recompute_wrapper(
        q_attn_bshd,
        k_attn_bsd,
        lse,
        topk_indices,
        softmax_scale,
        qhead_per_kv_head=qhead_per_kv_head,
    )
    return result["target"]


def _kl_loss_from_target_predict(
    target: Tensor,
    predict: Tensor,
    topk_indices: Tensor,
    loss_coeff: float,
    calculate_per_token_loss: bool = False,
) -> Tensor:
    """KL(target || predict) reduced over ``(B, S_q)`` and scaled by loss_coeff.

    Rows with no valid top-K positions (early query rows with ratio causal
    masking) contribute 0 to the loss — the sparse score kernels produce
    garbage for those rows, mirroring ``compute_dsa_indexer_loss``'s
    ``row_valid`` handling. The default mean is taken over all ``(B, S_q)``
    positions. Per-token-loss mode returns a raw local sum so finalize can
    apply the global token divisor.
    """
    eps = _CLIP_PROB_MIN
    t = target.clamp(min=eps)
    p = predict.clamp(min=eps)
    kl_per_row = (t * (torch.log(t) - torch.log(p))).sum(dim=-1)  # (B, S_q)

    row_valid = (topk_indices >= 0).any(dim=-1)  # (B, S_q)
    kl_per_row = torch.where(row_valid, kl_per_row, torch.zeros_like(kl_per_row))
    loss = kl_per_row.sum() if calculate_per_token_loss else kl_per_row.mean()
    return loss_coeff * loss


# ---------------------------------------------------------------------------
# Dense path (``sparse_loss=False``) — full-KV indexer loss
# ---------------------------------------------------------------------------


def _compute_dense_indexer_score(
    q_indexer_bshd: Tensor,
    k_indexer_bshd: Tensor,
    weights_bsh: Tensor,
    qhead_per_kv_head: int,
    indexer_softmax_scale: float,
    ratio: int,
) -> Tuple[Tensor, Tensor]:
    """Dense indexer score forward over the full ``S_k`` axis.

    Wraps :attr:`cudnn.DSA.dense_indexer_score_recompute_wrapper`. Returns
    ``(out, denom)`` where

    * ``out``    : ``(B, S_q, S_k)`` fp32, the raw head-reduced score
      ``S[b,q,k] = indexer_softmax_scale * sum_h ReLU(Q_h · K_k^T) · W_{b,q,h}``
      with the kernel's ``ratio``-causal mask applied to invalid columns.
    * ``denom``  : ``(B, S_q)`` fp32, the LSE denom of ``out`` along
      ``S_k`` — i.e. ``predict = exp(out - denom[..., None])`` is the
      indexer softmax distribution over the full KV.

    Both outputs are forwarded into :func:`_kl_loss_from_dense_scores`
    *and* saved for the dense-path backward, where the dense indexer-grad
    kernel consumes them directly.
    """
    _ensure_dsa_namespace()
    result = _DSA.dense_indexer_score_recompute_wrapper(
        q_indexer_bshd,
        k_indexer_bshd,
        weights_bsh,
        qhead_per_kv_head=qhead_per_kv_head,
        sm_scale=indexer_softmax_scale,
        ratio=ratio,
    )
    return result["out"], result["denom"]


def _compute_dense_attn_score(
    q_attn_bshd: Tensor,
    k_attn_bshd: Tensor,
    lse: Tensor,
    qhead_per_kv_head: int,
    softmax_scale: float,
    ratio: int,
) -> Tuple[Tensor, Tensor]:
    """Dense attention score forward over the full ``S_k`` axis.

    Wraps :attr:`cudnn.DSA.dense_attn_score_recompute_wrapper`. Returns
    ``(out, denom)`` where

    * ``out``   : ``(B, S_q, S_k)`` fp32, the head-summed unnormalized
      attention probability ``S[b,q,k] = sum_h exp(Q_h · K_k^T · scale - LSE[b,q,h])``
      with ``ratio`` causal mask applied.
    * ``denom`` : ``(B, S_q)`` fp32, the L1-norm denom ``sum_k S[b,q,:]``.
      ``target = out / denom[..., None]`` is the L1-normalized
      head-summed attention distribution.
    """
    _ensure_dsa_namespace()
    result = _DSA.dense_attn_score_recompute_wrapper(
        q_attn_bshd,
        k_attn_bshd,
        lse,
        softmax_scale,
        qhead_per_kv_head=qhead_per_kv_head,
        ratio=ratio,
    )
    return result["out"], result["denom"]


def _kl_loss_from_dense_scores(
    attn_score: Tensor,
    attn_l1norm: Tensor,
    index_score: Tensor,
    index_lse: Tensor,
    loss_coeff: float,
    calculate_per_token_loss: bool = False,
) -> Tensor:
    """KL(target || predict) over the **full** KV axis, averaged over ``(B, S_q)``.

    Derives ``target = attn_score / attn_l1norm`` (L1-normalised, matches
    ``compute_dsa_indexer_loss``'s ``attention_scores / sum`` step) and
    ``log_predict = index_score - index_lse`` (LSE-normalised log-softmax),
    then computes ``KL = sum_k target * (log target - log predict)`` and
    scales by ``loss_coeff``.

    Rows where the kernel's ``ratio`` causal mask leaves no valid KV
    position have ``attn_l1norm <= 0`` (L1) or ``index_lse == -inf``
    (LSE); those rows contribute 0 to the loss — the same ``row_valid``
    semantics as the reference ``compute_dsa_indexer_loss``.
    """
    eps = _CLIP_PROB_MIN
    # row_valid: rows with at least one un-masked KV position.
    row_valid = (attn_l1norm > eps) & torch.isfinite(index_lse)

    # Safe denoms: replace invalid rows with a finite value so target /
    # log-predict don't produce NaN; the row mask zeroes their KL below.
    safe_l1 = attn_l1norm.clamp(min=eps)
    safe_lse = torch.where(row_valid, index_lse, torch.zeros_like(index_lse))

    target = attn_score / safe_l1.unsqueeze(-1)
    target_clamped = target.clamp(min=eps)
    # Ratio-masked positions carry ``-inf`` indexer scores. They represent
    # zero target probability and must contribute zero rather than ``inf``
    # after the numerical epsilon clamp.
    position_valid = torch.isfinite(index_score)
    safe_index_score = torch.where(position_valid, index_score, torch.zeros_like(index_score))
    log_predict = safe_index_score - safe_lse.unsqueeze(-1)

    kl_terms = target_clamped * (torch.log(target_clamped) - log_predict)
    kl_terms = torch.where(position_valid, kl_terms, torch.zeros_like(kl_terms))
    kl_per_row = kl_terms.sum(dim=-1)  # (B, S_q)
    kl_per_row = torch.where(row_valid, kl_per_row, torch.zeros_like(kl_per_row))
    loss = kl_per_row.sum() if calculate_per_token_loss else kl_per_row.mean()
    return loss_coeff * loss


class FusedCSAIndexerSparseAttnFunc(torch.autograd.Function):
    """Path B: fused indexer (+KL loss) + sparse attention in one autograd.

    Differentiable w.r.t. ``query``, ``kv_full``, ``attn_sink``,
    ``q_indexer``, ``k_indexer``, ``weights``.

    Two indexer-loss variants, selected by the ``sparse_loss`` argument
    (matches ``compute_dsa_indexer_loss`` in the reference ``dsa.py``):

    * **Sparse loss** (``sparse_loss=True``) — KL is computed only over
      the top-K KV positions the indexer has selected.
    * **Dense loss** (``sparse_loss=False``, the default) — KL is
      computed over *all* causally valid KV positions.

    Both variants share the FlashMLA sparse-attention forward + the
    cuDNN sparse-attn backward; only the indexer-loss path branches.
    """

    @staticmethod
    def forward(
        ctx,
        # Sparse attn inputs (differentiable)
        query: Tensor,  # (sq, b, np, d) bf16
        kv_full: Tensor,  # (skv, b, d) bf16
        attn_sink: Tensor,  # (np,) f32
        # Window indices (not differentiable)
        window_idxs: Tensor,  # (b, sq, win_topk) int32
        # Indexer inputs (differentiable)
        q_indexer: Tensor,  # (sq, b, idx_nh, idx_hd) bf16
        k_indexer: Tensor,  # (n_comp, b, idx_hd) bf16
        weights: Tensor,  # (sq, b, idx_nh) bf16 — raw (unscaled)
        # Scalars
        indexer_topk: int,
        ratio: int,
        softmax_scale: float,
        indexer_softmax_scale: float,
        loss_coeff: float,
        sparse_loss: bool,
        kv_offset: int,
        calculate_per_token_loss: bool,
        out_rope: Optional[OutputRopeParams] = None,
        precision: str = "bf16",
        compact_workspace: BSHDCompactIndexerWorkspace | None = None,
        deterministic: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Fused forward: indexer scoring, sparse attention, KL loss, and indexer backward."""
        _ensure_dsa_namespace()

        sq, b, np_, d = query.shape
        skv = kv_full.shape[0]
        # ---- 1. Permute indexer inputs SBHD->BSHD ONCE. -------------------
        q_idx_bshd, k_idx_bsd, w_bsh, w_bsh_scaled = _sbhd_to_bshd_indexer_inputs(
            q_indexer, k_indexer, weights, indexer_softmax_scale
        )

        # ---- 2. Indexer scoring + top-K (with scores retained). -------------
        topk_indices_cmp, _, indexer_scores, compact_predict = _indexer_topk_core(
            q_idx_bshd,
            k_idx_bsd,
            w_bsh_scaled,
            indexer_topk,
            ratio,
            use_compact=True,
            return_softmax=loss_coeff > 0 and sparse_loss,
            compact_workspace=compact_workspace,
            precision=precision,
            deterministic=deterministic,
        )
        if loss_coeff > 0 and not sparse_loss and indexer_scores is None:
            indexer_scores = _DSA.indexer_forward_wrapper(
                q_idx_bshd, k_idx_bsd.unsqueeze(2), w_bsh_scaled, ratio=ratio
            )["scores"]

        # ---- 3. Combine indices (indexer first, then window). --------------
        compress_topk_idxs = torch.where(topk_indices_cmp >= 0, topk_indices_cmp + kv_offset, -1)
        combined_local = torch.cat([compress_topk_idxs, window_idxs], dim=-1)
        global_idxs = local_to_global_flat(combined_local, b)

        # The dense teacher still needs the original fixed window suffix.
        # Sparse attention no longer needs that segment boundary because the
        # partial FlashMLA ``lse_indexer`` is not a valid CSA denominator.
        window_global_idxs = global_idxs[:, indexer_topk:]
        global_idxs, topk_length = _compact_flat_topk_idxs(global_idxs)

        # ---- 4. FlashMLA forward with one compact index set. ---------------
        q_flat = query.reshape(sq * b, np_, d)
        kv_flat = kv_full.reshape(skv * b, d)
        out_flat, lse, _ = _csa_fwd_flash_mla(
            q_flat,
            kv_flat,
            global_idxs,
            softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            indexer_topk=0,
        )

        # cuDNN DSA backward assumes every slot is a non-negative address when
        # ``topk_length`` is supplied, including ignored suffix slots. Forward
        # has consumed the ``-1`` sentinels, so sanitize them without retaining
        # another TopK-sized tensor.
        global_idxs.clamp_min_(0)

        # ---- 5. Derive predict from indexer_scores, compute target. --------
        # Disabled indexer loss must not build teacher or prediction tensors.
        if loss_coeff > 0:
            # Attention-path tensors (detached — loss is not differentiable through them).
            q_attn_bshd = query.detach().permute(1, 0, 2, 3).contiguous()
            k_attn_compressed_bsd = kv_full[kv_offset:].detach().permute(1, 0, 2).contiguous()
            # FlashMLA returns a KV-only LSE. Include the per-head sink so sparse
            # loss sees the full selected-compressed + window + sink denominator.
            sparse_teacher_lse_bsqh = (
                torch.logaddexp(lse.detach().float(), attn_sink.detach().float().view(1, np_))
                .reshape(sq, b, np_)
                .permute(1, 0, 2)
                .contiguous()
            )

            if sparse_loss:
                if compact_predict is not None:
                    predict = compact_predict
                else:
                    # Derive predict: gather topk scores from indexer_scores → softmax.
                    safe_indices = topk_indices_cmp.clamp(min=0).long()
                    gathered_scores = torch.gather(indexer_scores, dim=2, index=safe_indices)
                    gathered_scores = torch.where(
                        topk_indices_cmp >= 0, gathered_scores, torch.finfo(torch.float32).min
                    )
                    predict = torch.softmax(gathered_scores, dim=-1)  # (b, sq, topk) fp32

                target = _compute_attn_target(
                    q_attn_bshd,
                    k_attn_compressed_bsd,
                    sparse_teacher_lse_bsqh,
                    topk_indices_cmp,
                    softmax_scale,
                    qhead_per_kv_head=np_,
                )

                indexer_loss = _kl_loss_from_target_predict(
                    target, predict, topk_indices_cmp, loss_coeff, calculate_per_token_loss
                )
            else:
                # Dense: use full indexer_scores directly + logsumexp.
                index_score = indexer_scores  # (b, sq, n_comp) fp32
                index_lse = torch.logsumexp(indexer_scores, dim=-1)  # (b, sq) fp32

                dense_teacher_lse = _compute_full_csa_teacher_lse(
                    q_attn_bshd,
                    q_flat,
                    kv_flat,
                    k_attn_compressed_bsd,
                    attn_sink,
                    window_global_idxs,
                    softmax_scale,
                    ratio,
                )
                attn_score, attn_l1norm = _compute_dense_attn_score(
                    q_attn_bshd,
                    k_attn_compressed_bsd.unsqueeze(2),
                    dense_teacher_lse,
                    qhead_per_kv_head=np_,
                    softmax_scale=softmax_scale,
                    ratio=ratio,
                )

                indexer_loss = _kl_loss_from_dense_scores(
                    attn_score,
                    attn_l1norm,
                    index_score,
                    index_lse,
                    loss_coeff,
                    calculate_per_token_loss,
                )

            # ---- 6. Eagerly compute indexer backward (grad_loss=1). ------------
            # The actual grad_loss scaling is deferred to backward (when
            # DSAIndexerLossAutoScaler provides the correct scale).
            indexer_loss_coeff = loss_coeff
            if calculate_per_token_loss:
                indexer_loss_coeff = loss_coeff * (b * sq)

            unit_grad_loss = torch.ones((), device=query.device, dtype=torch.float32)

            if sparse_loss:
                attn_score_for_bwd = target.clone()
                index_score_for_bwd = predict.clone()
                ig = _DSA.indexer_backward_wrapper(
                    q_idx_bshd,
                    w_bsh,
                    k_idx_bsd,
                    attn_score_for_bwd,
                    index_score_for_bwd,
                    topk_indices_cmp,
                    sm_scale=indexer_softmax_scale,
                    loss_coeff=indexer_loss_coeff,
                    grad_loss=unit_grad_loss,
                    block_I=128,
                )
            else:
                attn_score_for_bwd = attn_score.clone()
                index_score_for_bwd = index_score.clone()
                ig = _DSA.dense_indexer_backward_wrapper(
                    q_idx_bshd,
                    w_bsh,
                    k_idx_bsd,
                    attn_score_for_bwd,
                    attn_l1norm,
                    index_score_for_bwd,
                    index_lse,
                    sm_scale=indexer_softmax_scale,
                    loss_coeff=indexer_loss_coeff,
                    grad_loss=unit_grad_loss,
                    ratio=ratio,
                    block_I=128,
                )
            # BSHD -> SBHD (match input layout).
            precomputed_grad_q_indexer = ig["d_index_q"].permute(1, 0, 2, 3).contiguous()
            precomputed_grad_k_indexer = ig["d_index_k"].permute(1, 0, 2).contiguous()
            precomputed_grad_weights = ig["d_weights"].permute(1, 0, 2).contiguous()
        else:
            indexer_loss = torch.zeros((), device=query.device, dtype=torch.float32)
            precomputed_grad_q_indexer = torch.zeros_like(q_indexer)
            precomputed_grad_k_indexer = torch.zeros_like(k_indexer)
            precomputed_grad_weights = torch.zeros_like(weights)

        if out_rope is not None:
            out_rope.apply_(out_flat)
        ctx.out_rope = out_rope
        ctx.num_forward_inputs = len(ctx.needs_input_grad)
        # ---- 7. Save context (only sparse-attn bwd tensors + indexer grads).
        ctx.save_for_backward(
            q_flat,
            kv_flat,
            attn_sink,
            global_idxs,
            topk_length,
            out_flat,
            lse,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        )
        ctx.softmax_scale = softmax_scale
        ctx.sq = sq
        ctx.b = b
        ctx.np_ = np_
        ctx.d = d
        ctx.skv = skv

        # ---- 8. Return. ---------------------------------------------------
        d_v = out_flat.shape[-1]
        output = out_flat.reshape(sq, b, np_, d_v).reshape(sq, b, np_ * d_v)
        return output, indexer_loss

    @staticmethod
    def backward(ctx, grad_output, grad_loss):
        """Backward: sparse attention bwd + scale pre-computed indexer grads."""
        (
            q_flat,
            kv_flat,
            attn_sink,
            global_idxs,
            topk_length,
            out_flat,
            lse,
            precomputed_grad_q_indexer,
            precomputed_grad_k_indexer,
            precomputed_grad_weights,
        ) = ctx.saved_tensors

        sq, b, np_, d = ctx.sq, ctx.b, ctx.np_, ctx.d
        skv = ctx.skv

        # ---- 1. Sparse attn backward. -------------------------------------
        d_v = out_flat.shape[-1]
        dO_flat = grad_output.reshape(sq * b, np_, d_v)

        out_flat, dO_flat = undo_output_rope_for_backward(ctx.out_rope, out_flat, dO_flat)
        grad_query_flat, grad_kv_flat, d_sink = _csa_sparse_attention_backward(
            q_flat,
            kv_flat,
            out_flat,
            dO_flat,
            lse,
            attn_sink,
            global_idxs,
            ctx.softmax_scale,
            topk_length,
        )
        grad_query = grad_query_flat.reshape(sq, b, np_, d)
        grad_kv_full = grad_kv_flat.reshape(skv, b, d)

        # ---- 2. Scale pre-computed indexer grads by grad_loss. -------------
        grad_q_indexer = precomputed_grad_q_indexer * grad_loss
        grad_k_indexer = precomputed_grad_k_indexer * grad_loss
        grad_weights = precomputed_grad_weights * grad_loss

        # Grads: query, kv_full, attn_sink, window_idxs, q_indexer, k_indexer,
        #   weights, indexer_topk, ratio, softmax_scale, indexer_softmax_scale,
        #   loss_coeff, sparse_loss, kv_offset, calculate_per_token_loss
        return (
            grad_query,
            grad_kv_full,
            d_sink,
            None,
            grad_q_indexer,
            grad_k_indexer,
            grad_weights,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )[: ctx.num_forward_inputs]


def fused_csa_indexer_sparse_attn(
    query: Tensor,
    kv_full: Tensor,
    attn_sink: Tensor,
    window_idxs: Tensor,
    q_indexer: Tensor,
    k_indexer: Tensor,
    weights: Tensor,
    indexer_topk: int,
    ratio: int,
    softmax_scale: float,
    indexer_softmax_scale: float = 1.0,
    loss_coeff: float = 0.0,
    sparse_loss: bool = False,
    kv_offset: int = 0,
    calculate_per_token_loss: bool = False,
    out_rope: Optional[OutputRopeParams] = None,
    indexer_precision: str = "bf16",
    compact_workspace: BSHDCompactIndexerWorkspace | None = None,
    deterministic: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Path B (training): fused indexer (+KL loss) + sparse attention.

    See :class:`FusedCSAIndexerSparseAttnFunc` for the detailed data flow.

    Args:
        query:        ``(sq, b, np, d)`` bf16 SBHD — attention query.
        kv_full:      ``(skv, b, d)`` bf16 SBD — original + compressed KV.
        attn_sink:    ``(np,)`` f32 — learnable sink per head.
        window_idxs:  ``(b, sq, win_topk)`` int32 — local window indices.
        q_indexer:    ``(sq, b, idx_nh, idx_hd)`` bf16 — indexer query.
        k_indexer:    ``(n_comp, b, idx_hd)`` bf16 — indexer key (compressed).
        weights:      ``(sq, b, idx_nh)`` bf16 — raw indexer weights.
        indexer_topk: number of top-K compressed positions to select.
        ratio:        compression ratio used for the causal mask.
        softmax_scale: attention ``Q @ K^T`` scale, typically
            ``1/sqrt(v_head_dim)``.
        indexer_softmax_scale: indexer ``Q @ K^T`` scale, typically
            ``1/sqrt(idx_hd)``. Applied internally — caller passes raw
            (unscaled) ``weights``.
        loss_coeff:   coefficient scaling the KL divergence loss.
        sparse_loss:  if ``True``, KL is computed only over the top-K
            positions (cheap, less informative); if ``False`` (the
            default, matches ``transformer_config.dsa_indexer_use_sparse_loss``),
            KL is computed over the full causally-valid KV (more
            informative, matches the DeepSeek-V3.2 paper, larger
            intermediate-tensor footprint). See
            :class:`FusedCSAIndexerSparseAttnFunc` for the full data flow
            of each variant.
        kv_offset:    start of compressed region within ``kv_full``.
        calculate_per_token_loss: if True, report raw local KL sum and
            compensate the cuDNN backward wrappers' local averaging.

    Returns:
        ``(output, indexer_loss)`` where ``output`` is ``(sq, b, np * d_v)``
        bf16 and ``indexer_loss`` is a scalar f32.
    """
    if indexer_precision == "mxfp8" and loss_coeff > 0 and not sparse_loss:
        raise ValueError("MXFP8 indexer loss supports only sparse indexer loss")
    return FusedCSAIndexerSparseAttnFunc.apply(
        query,
        kv_full,
        attn_sink,
        window_idxs,
        q_indexer,
        k_indexer,
        weights,
        indexer_topk,
        ratio,
        softmax_scale,
        indexer_softmax_scale,
        loss_coeff,
        sparse_loss,
        kv_offset,
        calculate_per_token_loss,
        out_rope,
        indexer_precision,
        compact_workspace,
        deterministic,
    )


__all__ = [
    "CSASparseAttnFunc",
    "FusedCSAIndexerSparseAttnFunc",
    "build_flat_topk_idxs",
    "csa_sparse_attn",
    "fused_csa_indexer_sparse_attn",
    "indexer_topk",
    "local_to_global_flat",
]
