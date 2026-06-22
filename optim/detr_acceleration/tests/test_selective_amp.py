"""Unit tests for backbone-scoped AMP (technique #5).

The pure helpers (scoped_module_paths / resolve_module) run locally with no
torch. The torch-dependent behavior tests use pytest.importorskip so they skip
cleanly on the torch-less local env and run on Colab.
"""
from types import SimpleNamespace

import pytest

from optim.detr_acceleration.selective_amp import (
    BACKBONE_PATH,
    ENCODER_PATH,
    resolve_module,
    scoped_module_paths,
)


def test_paths_default_backbone_only():
    for cls in (
        "DetrForObjectDetection",
        "ConditionalDetrForObjectDetection",
        "DabDetrForObjectDetection",
    ):
        assert scoped_module_paths(cls) == [BACKBONE_PATH]


def test_paths_deformable_adds_encoder():
    assert scoped_module_paths("DeformableDetrForObjectDetection") == [
        BACKBONE_PATH,
        ENCODER_PATH,
    ]


def test_resolve_module_chain():
    leaf = object()
    root = SimpleNamespace(model=SimpleNamespace(backbone=leaf))
    assert resolve_module(root, "model.backbone") is leaf


def test_resolve_module_missing_raises_with_children():
    class Fake:
        def __init__(self):
            self.encoder = "e"

        def named_children(self):
            return [("encoder", self.encoder)]

    root = SimpleNamespace(model=Fake())
    with pytest.raises(AttributeError) as ei:
        resolve_module(root, "model.backbone")
    msg = str(ei.value)
    assert "backbone" in msg and "encoder" in msg


def test_cast_floats_recurses_and_preserves_non_floats():
    torch = pytest.importorskip("torch")
    from optim.detr_acceleration.selective_amp import _cast_floats

    t16 = torch.zeros(2, dtype=torch.float16)
    mask = torch.zeros(2, dtype=torch.bool)
    out = _cast_floats(
        ([t16, (t16, mask)], {"a": t16, "b": None}), torch.float32
    )
    lst, dct = out
    assert lst[0].dtype == torch.float32
    assert lst[1][0].dtype == torch.float32
    assert lst[1][1].dtype == torch.bool  # mask untouched
    assert dct["a"].dtype == torch.float32
    assert dct["b"] is None


def test_selective_autocast_cpu_passthrough():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from optim.detr_acceleration.selective_amp import apply_selective_autocast

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Conv2d(3, 4, 1)

    class Outer(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

        def forward(self, x):
            return self.model.backbone(x)

    m = Outer()
    apply_selective_autocast(m, ["model.backbone"])
    assert m._selective_amp_paths == ["model.backbone"]
    out = m(torch.randn(1, 3, 4, 4))
    assert out.dtype == torch.float32  # CPU: orig forward, fp32 throughout
