# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Failed autotune trials must not retain kernel inputs under manual GC."""

import gc
import weakref

import pytest
import torch

from megatron.core.tuning import interception
from megatron.core.tuning.policy import AutotunePolicy


@pytest.mark.parametrize("mode", ["auto", "pinned"])
def test_failed_trial_releases_exception_cycle(isolated_policy, monkeypatch, mode):
    class Autotuner:
        def run(self):
            pass

        def _bench(self, tensor):
            def raise_error(error):
                raise error

            try:
                raise_error(RuntimeError("candidate exceeded shared memory"))
            except RuntimeError:
                return [float("inf")] * 3

    monkeypatch.setattr(interception, "_autotuner_class", lambda: Autotuner)
    interception.install(AutotunePolicy(mode=mode))
    wrapped = Autotuner._bench
    interception.install(AutotunePolicy(mode=mode))
    assert Autotuner._bench is wrapped

    def run_trial():
        tensor = torch.ones(8)
        reference = weakref.ref(tensor)
        assert Autotuner()._bench(tensor) == [float("inf")] * 3
        return reference

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        assert run_trial()() is None
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("timings", [1.0, [1.0, 2.0, 3.0], [1.0, float("inf")]])
def test_successful_trial_preserves_result_without_collecting(
    isolated_policy, monkeypatch, timings
):
    class Autotuner:
        def _bench(self, *args, **kwargs):
            return timings

    monkeypatch.setattr(interception, "_autotuner_class", lambda: Autotuner)
    interception.install(AutotunePolicy(mode="auto"))

    def unexpected_collection(*args, **kwargs):
        pytest.fail("successful autotune trial triggered garbage collection")

    monkeypatch.setattr(gc, "collect", unexpected_collection)
    assert Autotuner()._bench() is timings
