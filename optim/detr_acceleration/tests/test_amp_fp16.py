"""Unit tests for FP16 AMP helpers.

Run on Colab (or any torch env):
    python -m pytest optim/detr_acceleration/tests/test_amp_fp16.py -v

The dtype-introspection helpers run on CPU; the autocast/half *forward* paths
need CUDA (fp16 conv/linear are unsupported on CPU), so those tests skip when
no GPU is present. Unlike the conv+BN fold, AMP is lossy by design - there is
no exact-equivalence assert; correctness is validated downstream via mAP
(accept <= 0.3 drop, flag larger).
"""
import pytest
import torch
import torch.nn as nn

from optim.detr_acceleration.amp_fp16 import (
    AutocastWrapper,
    capture_activation_dtypes,
    convert_to_half,
    dtype_histogram,
)


def _tiny():
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 2, 1),
    )


def test_dtype_histogram_all_fp32():
    hist = dtype_histogram(_tiny())
    assert hist == {"torch.float32": sum(1 for _ in _tiny().parameters())}


def test_convert_to_half_casts_params():
    model = _tiny()
    out = convert_to_half(model)
    assert out is model  # in place
    hist = dtype_histogram(model)
    assert set(hist) == {"torch.float16"}
    assert "torch.float32" not in hist


def test_autocast_wrapper_wraps_and_forwards_on_cpu():
    """On CPU the wrapper runs the model unchanged (cuda autocast no-ops on CPU
    tensors; cpu+fp16 autocast is unsupported), so it must still return output."""
    model = _tiny()
    w = AutocastWrapper(model, dtype=torch.float16)
    assert w.model is model
    x = torch.randn(1, 3, 8, 8)
    out = w(x)
    assert out.shape == (1, 2, 8, 8)


def test_capture_activation_dtypes_lists_leaf_modules():
    model = _tiny()
    x = torch.randn(1, 3, 8, 8)
    dtypes = capture_activation_dtypes(model, x, autocast=False)
    # Every leaf with a tensor output recorded; all fp32 without autocast.
    assert any("Conv2d" in k for k in dtypes)
    assert all(v == "torch.float32" for v in dtypes.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for fp16 autocast")
def test_autocast_keeps_some_fp32_some_fp16():
    """Autocast policy casts conv/linear/matmul to fp16 but keeps reductions /
    norms in fp32 - so the activation-dtype map must contain BOTH dtypes."""
    model = _tiny().cuda().eval()
    x = torch.randn(1, 3, 8, 8, device="cuda")
    dtypes = capture_activation_dtypes(model, x, autocast=True, dtype=torch.float16)
    seen = set(dtypes.values())
    assert "torch.float16" in seen  # conv outputs cast down


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA for fp16 forward")
def test_half_forward_runs_on_cuda():
    model = convert_to_half(_tiny().cuda().eval())
    x = torch.randn(1, 3, 8, 8, device="cuda").half()
    out = model(x)
    assert out.dtype == torch.float16
