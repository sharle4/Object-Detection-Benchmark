"""Forward-scoped cudnn.benchmark — DETR accel technique #6 (+cudnnbench).

Per-op T4 finding (the lever's justification): +convbn folds FrozenBN to ~0
(~13.5–14 ms across all 4 models) but Conv2d RISES ~3–6 ms — strongly
suspected cuDNN selecting a different/worse conv algorithm once the folded BN
scale changes the weights. torch.backends.cudnn.benchmark=True makes cuDNN
autotune per conv shape; our shapes are fixed (640x640 bs=1), the ideal case.
Measured both alone (+cudnnbench, control) and stacked (+convbn+cudnnbench,
the recovery hypothesis: convbn net toward ~13 ms instead of ~7 ms).

The flag is process-GLOBAL: set naively inside a config branch it would leak
into every later matrix cell and corrupt the deltas (the MSDA class of bug,
but cheaply toggleable). So the wrapper scopes it to the forward: save, set
True, run, restore in `finally`. The autotune cache persists process-wide but
is only CONSULTED while the flag is on, so other configs are untouched.
Autotuning runs on the first forwards per shape — absorbed by warmup (10 iters
in profile_ops, 50 in run_matrix).

Numerically this only changes WHICH conv algorithm runs (not the math), but
per project convention it is treated as lossy: no equivalence assert, mAP
validates (accept <= 0.3 drop).

torch is imported lazily (the wrapper class is built on first call) so
importing this module stays torch-free for the local test env.
"""
from __future__ import annotations

_WRAPPER_CLS = None


def _wrapper_cls():
    global _WRAPPER_CLS
    if _WRAPPER_CLS is not None:
        return _WRAPPER_CLS

    import torch
    import torch.nn as nn

    class CudnnBenchmarkWrapper(nn.Module):
        """Run the wrapped model with cudnn.benchmark=True, restoring after."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, *args, **kwargs):
            prev = torch.backends.cudnn.benchmark
            torch.backends.cudnn.benchmark = True
            try:
                return self.model(*args, **kwargs)
            finally:
                torch.backends.cudnn.benchmark = prev

    _WRAPPER_CLS = CudnnBenchmarkWrapper
    return CudnnBenchmarkWrapper


def wrap_cudnn_benchmark(model):
    """Wrap `model` so its forwards run under cudnn.benchmark=True."""
    return _wrapper_cls()(model)
