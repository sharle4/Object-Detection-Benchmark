"""NHWC (channels_last) memory format — DETR accel technique #7 (Tier-3).

Per-op T4 finding that motivates it: AMP's most reliable win is backbone
Conv2d (detr 1.6x, deformable 2.05x). On Tensor Cores, FP16 convolutions reach
full throughput with NHWC layouts (cuDNN picks tensor-core kernels without
internal transposes; expected +5–15% on the backbone per the Tier-3 roadmap).

`model.to(memory_format=torch.channels_last)` converts the 4D conv weights;
the input must be NHWC too, so the wrapper converts x per forward (~1 MB copy
at 640x640 — negligible). Measured as `+chlast+amp-backbone` so the delta vs
`+amp-backbone` isolates the layout effect; non-conv parts are layout-agnostic.

Lossy per convention (layout changes kernel selection): mAP validates.

torch is imported lazily (the wrapper class is built on first call) so
importing this module stays torch-free for the local test env.
"""
from __future__ import annotations

_WRAPPER_CLS = None


def apply_channels_last(model):
    """Convert the model's 4D params/buffers to channels_last, in place."""
    import torch

    model.to(memory_format=torch.channels_last)
    return model


def _wrapper_cls():
    global _WRAPPER_CLS
    if _WRAPPER_CLS is not None:
        return _WRAPPER_CLS

    import torch
    import torch.nn as nn

    class ChannelsLastInputWrapper(nn.Module):
        """Convert the input image to NHWC before the wrapped forward."""

        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            return self.model(x.to(memory_format=torch.channels_last))

    _WRAPPER_CLS = ChannelsLastInputWrapper
    return ChannelsLastInputWrapper


def wrap_channels_last_input(model):
    """Wrap `model` so its (single-tensor) input is converted to NHWC."""
    return _wrapper_cls()(model)
