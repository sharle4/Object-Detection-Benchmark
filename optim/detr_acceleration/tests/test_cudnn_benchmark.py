"""Tests for the forward-scoped cudnn.benchmark wrapper (technique #6).

All tests need torch (the wrapper class is built lazily on first use), so they
importorskip and run on Colab; locally they skip cleanly.
"""
import pytest


def test_flag_set_during_forward_and_restored():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark

    seen = {}

    class Probe(nn.Module):
        def forward(self, x):
            seen["flag"] = torch.backends.cudnn.benchmark
            return x

    prev = torch.backends.cudnn.benchmark
    w = wrap_cudnn_benchmark(Probe())
    w(torch.zeros(1))
    assert seen["flag"] is True
    assert torch.backends.cudnn.benchmark == prev


def test_flag_restored_on_exception():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark

    class Boom(nn.Module):
        def forward(self, x):
            raise RuntimeError("boom")

    prev = torch.backends.cudnn.benchmark
    w = wrap_cudnn_benchmark(Boom())
    with pytest.raises(RuntimeError):
        w(torch.zeros(1))
    assert torch.backends.cudnn.benchmark == prev


def test_module_import_is_torch_free():
    # Importing the module must not import torch (local env has none).
    import optim.detr_acceleration.cudnn_benchmark  # noqa: F401
