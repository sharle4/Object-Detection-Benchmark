"""Local (torch-free) tests for the MSDA kernel helpers.

ninja_available() returns a bool either way; kernel_is_active() returns None when
transformers isn't importable (the local case) and must not raise. The real
kernel-vs-fallback behavior is Colab-verified.
"""
from optim.detr_acceleration.msda_kernel import kernel_is_active, ninja_available


def test_ninja_available_returns_bool():
    assert isinstance(ninja_available(), bool)


def test_kernel_is_active_optional_bool_no_raise():
    v = kernel_is_active()
    assert v is None or isinstance(v, bool)
