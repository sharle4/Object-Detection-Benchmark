# Technique #3 — MSDA CUDA kernel lever — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:subagent-driven-development or superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Add the MSDA CUDA-kernel build gate as a tracked lever (`msda_kernel.py`) + a Colab verifier (`verify_msda.py`) that measures Deformable's kernel path vs the Part-1 fallback, with a small local-testable detection helper.

**Architecture:** #3 is a process-level build gate, NOT a per-config model transform (the MSDA kernel is global lazy state), so it does not touch `op_configs`/matrix/harness. `msda_kernel.py` exposes ninja-ensure + kernel-detection helpers; `verify_msda.py` loads Deformable, benchmarks, detects the path, and cross-references the Part-1 fallback CSV.

**Tech Stack:** Python 3.14 (local), `ninja` + transformers DeformableDetr (Colab T4), pytest.

---

## Task 1: `msda_kernel.py` + local test

**Files:**
- Create: `optim/detr_acceleration/msda_kernel.py`
- Test: `optim/detr_acceleration/tests/test_msda_kernel.py`

- [ ] **Step 1: Write the failing test**

Create `optim/detr_acceleration/tests/test_msda_kernel.py`:

```python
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
```

- [ ] **Step 2: Run it (fails — module missing)**

Run: `python -m pytest optim/detr_acceleration/tests/test_msda_kernel.py -q`
Expected: FAIL — `ModuleNotFoundError: ... msda_kernel`.

- [ ] **Step 3: Implement**

Create `optim/detr_acceleration/msda_kernel.py`:

```python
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
```

- [ ] **Step 4: Run it (passes)**

Run: `python -m pytest optim/detr_acceleration/tests/test_msda_kernel.py -q`
Expected: PASS (2 tests).

Run: `python -m py_compile optim/detr_acceleration/msda_kernel.py`
Expected: exit 0.

- [ ] **Step 5: Commit**

```bash
git add optim/detr_acceleration/msda_kernel.py optim/detr_acceleration/tests/test_msda_kernel.py
git commit -m "feat(optim): msda_kernel helpers - technique #3 build gate

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: `verify_msda.py`

**Files:**
- Create: `optim/detr_acceleration/verify_msda.py`

Torch-dependent; local bar `py_compile`.

- [ ] **Step 1: Write it**

Create `optim/detr_acceleration/verify_msda.py`:

```python
"""Colab verifier for the MSDA CUDA kernel (technique #3) on Deformable-DETR.

Loads deformable_detr_r50, runs the Part 1 latency protocol, detects whether the
compiled MSDA kernel or the pure-PyTorch fallback is active, and cross-references the
Part 1 baseline (the fallback ~263 ms) to report the kernel speedup. With --ensure-ninja
it installs ninja first (must precede the Deformable import to take effect, so run it in a
FRESH runtime before any Deformable model was loaded).

Usage on Colab:
    python -m optim.detr_acceleration.verify_msda --ensure-ninja
    python -m optim.detr_acceleration.verify_msda
"""
from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

PART1_CSV = (
    Path(__file__).resolve().parents[2] / "results" / "distill" / "baseline_detr_family.csv"
)
MODEL = "deformable_detr_r50"


def _part1_fallback_ms():
    if not PART1_CSV.exists():
        return None
    try:
        with PART1_CSV.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("model") == MODEL and r.get("latency_mean_ms"):
                    return float(r["latency_mean_ms"])
    except Exception:  # noqa: BLE001
        return None
    return None


def main(argv) -> int:
    import torch

    from optim.detr_acceleration.msda_kernel import (
        ensure_ninja, kernel_is_active, ninja_available,
    )
    from optim.detr_acceleration.op_configs import get_input

    if "--ensure-ninja" in argv:
        print(f"[msda] ninja before: {ninja_available()}")
        ok = ensure_ninja(quiet=True)
        print(f"[msda] ninja after ensure: {ok}  (must precede the first Deformable import)")
    else:
        print(f"[msda] ninja available: {ninja_available()}")

    if not torch.cuda.is_available():
        print("WARNING: no CUDA - the MSDA kernel needs a GPU; numbers not comparable.")

    load = importlib.import_module(f"models.detr.{MODEL}.load").load_model
    model = load()
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    from utils.loop_bench import benchmark_inference

    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
    active = kernel_is_active()
    path = {True: "compiled CUDA kernel", False: "pure-PyTorch fallback",
            None: "unknown"}[active]

    print(f"\n[{MODEL}] MSDA path: {path}")
    print(f"  latency mean={lat['mean_ms']:.2f}ms p50={lat['p50']:.2f}ms "
          f"p95={lat['p95']:.2f}ms fps={lat['fps']:.1f}")
    fb = _part1_fallback_ms()
    if fb:
        sp = fb / lat["mean_ms"] if lat["mean_ms"] else float("nan")
        print(f"  Part-1 fallback baseline: {fb:.1f}ms  ->  {sp:.2f}x "
              f"({'kernel active' if active else 'no kernel speedup detected'})")
        if active is False:
            print("  NOTE: kernel not active - run with --ensure-ninja in a FRESH runtime "
                  "(before any Deformable load) to build it.")
    print("\n[framing] report the fallback (~263ms, cross-team comparable, no build) AND the "
          "kernel number (deployable). mAP is identical either way.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 2: Verify**

Run: `python -m py_compile optim/detr_acceleration/verify_msda.py`
Expected: exit 0.

- [ ] **Step 3: Commit**

```bash
git add optim/detr_acceleration/verify_msda.py
git commit -m "feat(optim): verify_msda - Colab verifier for the MSDA kernel build gate

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: Notebook 05 section + roadmap + CLAUDE.md

**Files:**
- Modify: `utils/notebooks/05_run_optim_experiments.ipynb`
- Modify: `CLAUDE.md` (untracked/local — update on disk, do NOT git-add)

Edit the notebook with a Python script (NOT a heredoc).

- [ ] **Step 1: Insert a "Technique #3" markdown + run cell**

Insert, immediately before the "## Benchmark matrix" markdown cell, two cells:

markdown id `msda-md-header`, source lines:
```
## Technique #3 - MSDA CUDA kernel (Deformable-DETR)

**Part 1 finding:** Deformable's ~263 ms is dominated by MultiScaleDeformableAttention. HF
runs a pure-PyTorch MSDA fallback unless its custom CUDA kernel is JIT-compiled, which needs
`ninja` importable *before the first Deformable import*. With the kernel MSDA is ~3x faster
(~90 ms vs 263 ms); mAP is identical. Because the kernel is **global, lazy, build-time** state
(not a per-instance toggle), #3 is measured by its own verifier against the Part-1 fallback -
it is NOT a matrix config. Run `--ensure-ninja` in a FRESH runtime (before any Deformable
model was loaded this session).
```

code id `msda-run`, source lines:
```
!python -m optim.detr_acceleration.verify_msda --ensure-ninja
```

- [ ] **Step 2: Roadmap row #3 -> landed**

Change the `| 3 | MSDA CUDA kernel | ...` row's Status cell from `queued - Colab-build-gated, not started` to `**landed** (Colab-build-gated)`.

- [ ] **Step 3: Validate JSON**

Run: `python -c "import nbformat; nbformat.read('utils/notebooks/05_run_optim_experiments.ipynb', as_version=4); print('OK')"`
Expected: `OK`.

- [ ] **Step 4: CLAUDE.md bullet (local only, not committed)**

Add, after the `torch_compile.py` bullet in the DETR-acceleration section:
```
- **`msda_kernel.py` (technique #3, Colab-build-gated):** `ensure_ninja()` / `ninja_available()` / `kernel_is_active()` for HF Deformable's `MultiScaleDeformableAttention` CUDA kernel (~90 ms vs 263 ms fallback; same mAP). The kernel is **global lazy build-time state**, so #3 is **not** a matrix config (the matrix loads Deformable's baseline first, locking the path) — it's a process-level gate measured by `verify_msda.py` against the Part-1 fallback. `ensure_ninja` must run **before the first Deformable import** (fresh runtime). `kernel_is_active()` is best-effort/version-tolerant (returns `None` if the HF symbol moved). `python -m optim.detr_acceleration.verify_msda --ensure-ninja`.
```
Do NOT `git add CLAUDE.md`.

- [ ] **Step 5: Commit (notebook only)**

```bash
git add utils/notebooks/05_run_optim_experiments.ipynb
git commit -m "docs(optim): notebook 05 technique #3 section + roadmap (MSDA landed)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Colab verification (manual — requires T4, fresh runtime)

- [ ] `!python -m optim.detr_acceleration.verify_msda --ensure-ninja` in a fresh runtime → MSDA path "compiled CUDA kernel", ~90 ms, ~3× vs Part-1 fallback.
- [ ] (Comparison) in a runtime without ninja → "pure-PyTorch fallback", ~263 ms, guidance printed.

---

## Self-review notes

- **Spec coverage:** ninja helpers + detection (Task 1), verifier (Task 2), notebook/roadmap/CLAUDE.md (Task 3), Colab gate (Task 4). The "not a matrix config" decision is honored (no op_configs/config-list changes).
- **Type consistency:** `kernel_is_active() -> Optional[bool]` consumed by the verifier's `{True/False/None}` path map; `ensure_ninja`/`ninja_available` return `bool`. `MODEL`/`PART1_CSV` constants used consistently.
- **No placeholders:** every code step is complete.
