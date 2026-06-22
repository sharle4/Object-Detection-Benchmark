"""MultiScaleDeformableAttention CUDA kernel - DETR accel technique #3.

Part 1 finding: Deformable-DETR's 263 ms is dominated by MultiScaleDeformableAttention.
HF's DeformableDetrModel runs a pure-PyTorch MSDA fallback UNLESS its custom CUDA kernel
is JIT-compiled, which happens only when `ninja` is importable (and CUDA is available) at
the time the kernel is first loaded. With the kernel, MSDA runs ~3x faster (~90 ms vs
263 ms on a T4); mAP is identical either way.

This lever is unusual: the kernel is GLOBAL, lazy, build-time process state, not a
per-model transform you can toggle on one instance. Once HF has loaded (or failed to
load) the kernel in a process, every Deformable model in that process uses that path. So
#3 is not a build_config_model branch (the matrix loads Deformable's baseline first,
locking the path before a `+msda` cell could change it) - it is a session/process-level
build gate, measured by verify_msda.py against the Part-1 fallback number.
"""
from __future__ import annotations

from typing import Optional


def ninja_available() -> bool:
    """True if `import ninja` works (the gate HF checks before building MSDA)."""
    try:
        import ninja  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def ensure_ninja(*, quiet: bool = True) -> bool:
    """pip-install ninja if missing; return whether it is importable afterwards.

    MUST run before the first `transformers ... deformable_detr` import: HF decides
    kernel-vs-fallback when the kernel is first loaded and won't revisit it.
    """
    if ninja_available():
        return True
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "pip", "install"]
    if quiet:
        cmd.append("-q")
    cmd.append("ninja")
    try:
        subprocess.run(cmd, check=True)
    except Exception as e:  # noqa: BLE001
        print(f"[msda] ninja install failed: {e!r}")
        return False
    import importlib

    importlib.invalidate_caches()
    return ninja_available()


def kernel_is_active() -> Optional[bool]:
    """Best-effort: did HF load the compiled MSDA kernel (True) or the fallback (False)?

    Returns None if transformers isn't importable or the internal symbol can't be found
    (version-dependent) - the verifier then just reports the measured latency. The kernel
    is loaded lazily on the first MSDA forward, so call this AFTER a forward pass.
    """
    try:
        import transformers.models.deformable_detr.modeling_deformable_detr as m
    except Exception:  # noqa: BLE001
        return None
    if hasattr(m, "MultiScaleDeformableAttention"):
        return getattr(m, "MultiScaleDeformableAttention") is not None
    return None
