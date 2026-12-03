# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# GTP correctness adaptations from https://github.com/yuzhongw-nvidia/Megatron-LM
# Revision: 019e0775b563e0a351dfa7bbacf00ef4d47c248a (BSD-3-Clause).

"""Count GTP output-head contributions within one gradient-accumulation window."""

from dataclasses import dataclass


@dataclass
class WgradAccumulationWindow:
    """Permit early reduction only after all declared forward uses have backpropagated.

    Ambiguous uses (checkpointed forwards, recomputation, or untracked backwards) fall
    back to the final GTP fence. Counts never depend on a previous iteration's batch size.
    """

    _pending_backwards: int = 0
    _forward_complete: bool = False
    _fence_only: bool = False
    _complete: bool = False

    def record_forward(self, *, grad_enabled: bool) -> None:
        """Count an ordinary use or select the conservative final-fence fallback."""
        if self._complete:
            raise RuntimeError("GTP forward after the accumulated gradient was reduced")
        if not grad_enabled or self._forward_complete:
            self._fence_only = True
        if not self._fence_only:
            self._pending_backwards += 1

    def finish_forward(self) -> None:
        """Declare the last original forward for this window."""
        self._forward_complete = True

    def record_backward(self) -> None:
        """Record a contribution before writing its gradient to the shared buffer."""
        if self._complete:
            raise RuntimeError("GTP backward exceeded the declared forward count")
        if self._fence_only:
            return
        if self._pending_backwards <= 0:
            if self._forward_complete:
                raise RuntimeError("GTP backward exceeded the declared forward count")
            self._fence_only = True
            return
        self._pending_backwards -= 1
        self._complete = self._forward_complete and self._pending_backwards == 0

    @property
    def ready_to_reduce(self) -> bool:
        """Whether the final counted backward has arrived."""
        return self._complete

    def reset(self) -> None:
        """Forget this window only after the final GTP fence."""
        self._pending_backwards = 0
        self._forward_complete = False
        self._fence_only = False
        self._complete = False
