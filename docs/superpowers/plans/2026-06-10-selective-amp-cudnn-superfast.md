# Techniques #5–#8 (selective AMP, cuDNN re-autotune, channels-last, superfast) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Land the four data-driven acceleration configs the first T4 `profile_ops` run pointed to — `+amp-backbone`, `+cudnnbench`/`+convbn+cudnnbench`, `+chlast+amp-backbone`, `+superfast` — each measurable per-op (profile_ops) and wall-clock (run_matrix).

**Architecture:** One lever module per technique under `optim/detr_acceleration/` (torch-free at import, torch lazy inside functions), one branch each in `op_configs.build_config_model`, one entry each in `run_matrix.BASE_CONFIGS` + `profile_ops.PROFILED_CONFIGS`, one Colab verifier each (sharing a new `verify_common.py`). Spec: `docs/superpowers/specs/2026-06-10-selective-amp-cudnn-superfast-design.md` — read it first.

**Tech Stack:** PyTorch (Colab T4 only — local env is Python 3.14 with NO torch), pytest locally for pure helpers (`pytest.importorskip("torch")` for torch-dependent tests so they skip cleanly locally), `py_compile` as the local bar for torch paths.

**Hard constraints (from CLAUDE.md):**
- Local env has no torch: every new module must import torch lazily so `import optim.detr_acceleration.X` succeeds locally.
- All configs here are lossy → NO equivalence assert (except the convbn sub-step which keeps its existing scale-aware gate); mAP validates (accept ≤0.3 drop, flag larger).
- A failed (model × config) is recorded in `notes`, never aborts the matrix/harness (the harnesses' try/except already does this — don't add raising paths outside `build_config_model`).
- One commit per technique. Commit messages end with `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.
- Edit the 05 notebook with a Python script file (NEVER a shell heredoc — it mangles `\n`).
- CLAUDE.md gets updated on disk but is NEVER `git add`ed.

---

### Task 1: Technique #5 — backbone-scoped AMP (`+amp-backbone`)

**Files:**
- Create: `optim/detr_acceleration/selective_amp.py`
- Create: `optim/detr_acceleration/tests/test_selective_amp.py`
- Create: `optim/detr_acceleration/tests/test_op_configs.py`
- Create: `optim/detr_acceleration/verify_common.py`
- Create: `optim/detr_acceleration/verify_amp_backbone.py`
- Modify: `optim/detr_acceleration/op_configs.py` (KNOWN_CONFIGS + 2 branches)
- Modify: `optim/detr_acceleration/run_matrix.py:47` (BASE_CONFIGS)
- Modify: `optim/detr_acceleration/profile_ops.py:160` (PROFILED_CONFIGS)

- [ ] **Step 1: Write the failing tests**

Create `optim/detr_acceleration/tests/test_selective_amp.py`:

```python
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
```

Create `optim/detr_acceleration/tests/test_op_configs.py`:

```python
"""Local drift guard: the two tools' config lists stay within KNOWN_CONFIGS.

Runs with no torch (op_configs / run_matrix / profile_ops import torch lazily).
"""
from optim.detr_acceleration.op_configs import KNOWN_CONFIGS
from optim.detr_acceleration.profile_ops import PROFILED_CONFIGS
from optim.detr_acceleration.run_matrix import BASE_CONFIGS


def test_base_configs_are_known():
    assert set(BASE_CONFIGS) <= set(KNOWN_CONFIGS)


def test_profiled_configs_are_known_and_skip_baseline():
    assert set(PROFILED_CONFIGS) <= set(KNOWN_CONFIGS)
    assert "baseline" not in PROFILED_CONFIGS


def test_no_duplicate_configs():
    for lst in (KNOWN_CONFIGS, BASE_CONFIGS, PROFILED_CONFIGS):
        assert len(lst) == len(set(lst))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest optim/detr_acceleration/tests/test_selective_amp.py optim/detr_acceleration/tests/test_op_configs.py -v`
Expected: FAIL/ERROR — `ModuleNotFoundError: No module named 'optim.detr_acceleration.selective_amp'` and `ImportError: cannot import name 'KNOWN_CONFIGS'`.

- [ ] **Step 3: Create `optim/detr_acceleration/selective_amp.py`**

```python
"""Backbone-scoped FP16 autocast — DETR accel technique #5 (+amp-backbone).

Per-op T4 finding (the lever's justification): full-model autocast (+amp,
technique #2) wins on the backbone Conv2d (detr 1.6x, deformable 2.05x) and on
Deformable's encoder Linear (3.07x — the ~13k multi-scale-token GEMMs), but
REGRESSES the transformer-head Linear 0.50–0.67x (−4 to −12 ms) on
detr/cond/dab: at bs=1 the decoder matmuls are tiny and the FP16 cast overhead
beats the Tensor-Core benefit. This lever scopes autocast to where it wins —
the backbone (plus, on Deformable, the encoder) — and keeps the head FP32.

Mechanism: patch each scoped submodule's `forward` in place with a closure that
runs the original forward under torch.autocast(cuda, fp16) and casts every
floating tensor in the output back to FP32 (the boundary cast — without it the
FP16 features meet an FP32 head Linear and we get the documented
`mat1 and mat2 must have the same dtype` failure). In-place patching is safe
because build_config_model loads a FRESH model per config.

Lossy (like #2): no equivalence assert; validate via mAP (accept <= 0.3 drop).

torch is imported lazily so scoped_module_paths / resolve_module stay
torch-free and locally unit-testable (the local env has no torch).
"""
from __future__ import annotations

from typing import List, Optional

BACKBONE_PATH = "model.backbone"
ENCODER_PATH = "model.encoder"


def scoped_module_paths(model_class_name: str) -> List[str]:
    """Dotted paths to autocast for one model class.

    All four HF variants (Detr/ConditionalDetr/DabDetr/DeformableDetr
    ForObjectDetection) expose the ResNet backbone at `model.backbone`.
    Deformable additionally gets its encoder: the per-op data showed its
    encoder GEMMs are AMP's single biggest win (3.07x), while the small
    models' encoders sit with the head on the regression side.
    """
    if "Deformable" in model_class_name:
        return [BACKBONE_PATH, ENCODER_PATH]
    return [BACKBONE_PATH]


def resolve_module(root, path: str):
    """getattr-chain `root.a.b` for path "a.b", with a helpful error.

    On a missing attribute, lists the available named_children (when the node
    is an nn.Module) so the harness `notes` column says what WAS there.
    """
    obj = root
    for part in path.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            avail = None
            nc = getattr(obj, "named_children", None)
            if callable(nc):
                try:
                    avail = [n for n, _ in nc()]
                except Exception:  # noqa: BLE001
                    avail = None
            raise AttributeError(
                f"cannot resolve '{path}': no attribute '{part}' on "
                f"{type(obj).__name__}"
                + (f" (children: {avail})" if avail is not None else "")
            ) from None
    return obj


def _cast_floats(obj, dtype):
    """Recursively cast floating tensors to `dtype`, preserving structure.

    Handles tensors, tuples (incl. namedtuples), lists and dict-likes (incl.
    HF ModelOutput — mutated in place, which keeps its type and attribute
    sync). Non-floating tensors (bool masks, int indices) and non-tensor
    leaves pass through unchanged.
    """
    import torch

    if torch.is_tensor(obj):
        return obj.to(dtype) if obj.is_floating_point() else obj
    if isinstance(obj, tuple):
        vals = [_cast_floats(o, dtype) for o in obj]
        return type(obj)(*vals) if hasattr(obj, "_fields") else tuple(vals)
    if isinstance(obj, list):
        return [_cast_floats(o, dtype) for o in obj]
    if isinstance(obj, dict):
        for k in list(obj.keys()):
            obj[k] = _cast_floats(obj[k], dtype)
        return obj
    return obj


def apply_selective_autocast(model, paths: Optional[List[str]] = None, *,
                             dtype=None):
    """Patch each scoped submodule to run under fp16 autocast, outputs fp32.

    Mutates `model` in place and returns it. `paths` defaults to
    scoped_module_paths(type(model).__name__). Without CUDA the original
    forward runs unchanged (keeps CPU unit tests runnable; cuda autocast is
    meaningless there anyway).
    """
    import functools

    import torch

    if dtype is None:
        dtype = torch.float16
    if paths is None:
        paths = scoped_module_paths(type(model).__name__)

    for path in paths:
        module = resolve_module(model, path)
        orig = module.forward

        @functools.wraps(orig)
        def wrapped(*args, _orig=orig, **kwargs):
            if not torch.cuda.is_available():
                return _orig(*args, **kwargs)
            with torch.autocast(device_type="cuda", dtype=dtype):
                out = _orig(*args, **kwargs)
            return _cast_floats(out, torch.float32)

        module.forward = wrapped
        module._selective_autocast = True  # type: ignore[attr-defined]

    model._selective_amp_paths = list(paths)  # type: ignore[attr-defined]
    return model
```

- [ ] **Step 4: Wire `op_configs.py`**

Add after the `DEFAULT_MODELS` list (module level, torch-free):

```python
# Every config string build_config_model understands, in canonical matrix
# order. Torch-free so the local drift-guard test (test_op_configs.py) can
# assert run_matrix.BASE_CONFIGS / profile_ops.PROFILED_CONFIGS stay in sync.
KNOWN_CONFIGS = [
    "baseline", "+convbn", "+amp", "+convbn+amp",
    "+amp-backbone", "+convbn+amp-backbone",
    "+compile", "+compile+amp",
]
```

In `build_config_model`, extend the function-top imports:

```python
    from optim.detr_acceleration.selective_amp import (
        apply_selective_autocast,
        scoped_module_paths,
    )
```

and add two branches before the `if config == "+compile":` branch:

```python
    if config == "+amp-backbone":
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        return m, "fp16-autocast(scoped)", "backbone-scoped amp", (
            f"autocast only {'+'.join(paths)}; head fp32 (keeps the "
            "Conv2d/encoder-GEMM win, drops the bs=1 head-Linear regression)"
        )

    if config == "+convbn+amp-backbone":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        return m, "fp16-autocast(scoped)", (
            "conv+frozenbn fold + backbone-scoped amp"
        ), f"folded {n} pairs, then autocast only {'+'.join(paths)} (superfast minus head-compile)"
```

Also extend the module docstring's technique list mention: change `(#1 convbn, #2 amp, #4 torch.compile have; #5 CUDA graphs will)` to `(#1 convbn, #2 amp, #4 torch.compile, #5 amp-backbone have)`.

- [ ] **Step 5: Wire the tool lists**

`run_matrix.py` — replace the BASE_CONFIGS line:

```python
BASE_CONFIGS = [
    "baseline", "+convbn", "+amp", "+convbn+amp",
    "+amp-backbone", "+convbn+amp-backbone",
    "+compile", "+compile+amp",
]
```

`profile_ops.py` — replace the PROFILED_CONFIGS line:

```python
PROFILED_CONFIGS = [
    "+convbn", "+amp", "+convbn+amp",
    "+amp-backbone", "+convbn+amp-backbone",
    "+compile", "+compile+amp",
]
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python -m pytest optim/detr_acceleration/tests/test_selective_amp.py optim/detr_acceleration/tests/test_op_configs.py -v`
Expected: pure tests PASS; the two torch tests SKIP (`could not import 'torch'`). Then confirm no regression: `python -m pytest optim/detr_acceleration/tests/test_run_matrix.py optim/detr_acceleration/tests/test_profile_ops.py optim/detr_acceleration/tests/test_msda_kernel.py -v` → all PASS.

- [ ] **Step 7: Create `optim/detr_acceleration/verify_common.py`**

```python
"""Shared helpers for the per-technique Colab verifiers (#5/#6/#8).

Each verifier benches a handful of op_configs configs with the Part 1 protocol
(50 warmup + 1000 iters, torch.cuda.Event) on the shared report-protocol input
(op_configs.get_input, 640x640), so verifier numbers and matrix numbers agree.
mAP (--map) uses the team 2000-image subset; lossy configs accept <= 0.3 drop.

torch / utils imports are lazy: importing this module needs neither, so it
py_compiles locally (the local bar for torch modules).
"""
from __future__ import annotations

MAP_DROP_TOL = 0.3  # accept up to this absolute mAP drop vs FP32 baseline


def bench_configs(model_name: str, configs, x):
    """[(config, lat_dict_or_None, notes)] — failures recorded, never raised."""
    from utils.loop_bench import benchmark_inference

    from optim.detr_acceleration.op_configs import build_config_model

    out = []
    for config in configs:
        try:
            bm, _prec, _opt, notes = build_config_model(model_name, config, x)
            lat = benchmark_inference(bm, x, n_warmup=50, n_iters=1000)
            out.append((config, lat, notes))
            del bm
        except Exception as e:  # noqa: BLE001 — record, keep going
            import traceback

            traceback.print_exc()
            out.append((config, None, f"FAILED: {type(e).__name__}: {e}"))
        _cuda_gc()
    return out


def _cuda_gc():
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def print_table(results):
    """Aligned per-config table with speedup vs the in-session baseline."""
    base = next((lat for c, lat, _ in results if c == "baseline" and lat), None)
    for config, lat, notes in results:
        if lat is None:
            print(f"  {config:24s} FAILED - {notes}")
            continue
        sp = f"{base['p50'] / lat['p50']:.3f}x" if base else "n/a"
        print(f"  {config:24s} p50={lat['p50']:7.2f}ms p95={lat['p95']:7.2f}ms "
              f"fps={lat['fps']:6.1f}  ({sp} vs baseline)")


def map_for_config(model_name: str, config: str, x):
    """mAP of one built config on the team 2000-image subset (slow)."""
    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    from optim.detr_acceleration.op_configs import build_config_model

    bm = build_config_model(model_name, config, x)[0]
    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(bm, ds, output_adapter=detr_adapter)["mAP"]


def report_map(model_name: str, x, configs):
    """Print baseline mAP and per-config drops; flag drops > MAP_DROP_TOL."""
    print("[mAP] evaluating (2000-image subset) - slow...")
    base = map_for_config(model_name, "baseline", x)
    print(f"[mAP] baseline: {base:.4f}")
    for config in configs:
        try:
            m = map_for_config(model_name, config, x)
            drop = base - m
            flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
            print(f"[mAP] {config}: {m:.4f}  (drop {drop:+.4f}){flag}")
        except Exception:  # noqa: BLE001
            import traceback

            traceback.print_exc()
```

- [ ] **Step 8: Create `optim/detr_acceleration/verify_amp_backbone.py`**

```python
"""Colab verifier for backbone-scoped AMP (technique #5, +amp-backbone).

Benches baseline vs full-model +amp vs +amp-backbone with the Part 1 protocol
on the report-protocol 640x640 input (op_configs.get_input). The per-op T4
finding this lever answers: full +amp regresses the head Linear 0.50-0.67x at
bs=1 while the backbone Conv2d (and Deformable's encoder GEMMs) win — scoping
autocast to the backbone keeps the win and drops the regression (clearest on
conditional/dab, where full +amp was nearly a wash in the head).

Also prints the FP16/FP32 leaf split per region (the head staying all-FP32 is
the structural check) and, with --map, mAP for +amp and +amp-backbone
(accept <= 0.3 drop, flag larger).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_amp_backbone detr_r50
    python -m optim.detr_acceleration.verify_amp_backbone conditional_detr_r50 dab_detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = ["baseline", "+amp", "+amp-backbone"]


def _dtype_split_by_region(model_name: str, x):
    """{region: {dtype: n_leaves}} for the +amp-backbone-built model.

    capture_activation_dtypes with autocast=False: the patched submodules
    enter autocast themselves, so fp16 leaf outputs appear exactly where the
    scope is. Everything outside the scoped paths buckets to "head/other".
    """
    from collections import Counter

    from optim.detr_acceleration.amp_fp16 import capture_activation_dtypes
    from optim.detr_acceleration.op_configs import build_config_model
    from optim.detr_acceleration.selective_amp import scoped_module_paths

    m = build_config_model(model_name, "+amp-backbone", x)[0]
    paths = scoped_module_paths(type(m).__name__)
    dtypes = capture_activation_dtypes(m, x, autocast=False)
    split: dict = {}
    for key, dt in dtypes.items():
        qual = key.rsplit("::", 1)[0]
        region = next(
            (p for p in paths if qual == p or qual.startswith(p + ".")),
            "head/other",
        )
        split.setdefault(region, Counter())[dt] += 1
    return {k: dict(v) for k, v in split.items()}


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (+amp-backbone, technique #5) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    try:
        split = _dtype_split_by_region(model_name, x)
        for region, counts in split.items():
            print(f"  [dtypes] {region}: {counts}")
        head = split.get("head/other", {})
        fp16_in_head = sum(v for k, v in head.items() if "float16" in k)
        if fp16_in_head == 0:
            print("  [check] head stayed FP32")
        else:
            print(f"  [check] WARNING: {fp16_in_head} fp16 leaves in the head")
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()

    if run_map:
        report_map(model_name, x, ["+amp", "+amp-backbone"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - fp16 autocast needs a GPU.")
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 9: Local verification**

Run: `python -m pytest optim/detr_acceleration/tests/test_selective_amp.py optim/detr_acceleration/tests/test_op_configs.py optim/detr_acceleration/tests/test_run_matrix.py optim/detr_acceleration/tests/test_profile_ops.py optim/detr_acceleration/tests/test_msda_kernel.py -v`
Expected: all PASS (2 SKIPs in test_selective_amp).
Run: `python -m py_compile optim/detr_acceleration/selective_amp.py optim/detr_acceleration/verify_common.py optim/detr_acceleration/verify_amp_backbone.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0, no output.

- [ ] **Step 10: Commit**

```
git add optim/detr_acceleration/selective_amp.py optim/detr_acceleration/verify_common.py optim/detr_acceleration/verify_amp_backbone.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_selective_amp.py optim/detr_acceleration/tests/test_op_configs.py
git commit -m "feat(optim): technique #5 backbone-scoped AMP (+amp-backbone) per per-op T4 findings"
```

---

### Task 2: Technique #6 — forward-scoped cudnn.benchmark (`+cudnnbench`, `+convbn+cudnnbench`)

**Files:**
- Create: `optim/detr_acceleration/cudnn_benchmark.py`
- Create: `optim/detr_acceleration/tests/test_cudnn_benchmark.py`
- Create: `optim/detr_acceleration/verify_cudnn_bench.py`
- Modify: `optim/detr_acceleration/op_configs.py` (KNOWN_CONFIGS + 2 branches)
- Modify: `optim/detr_acceleration/run_matrix.py` (BASE_CONFIGS)
- Modify: `optim/detr_acceleration/profile_ops.py` (PROFILED_CONFIGS)

- [ ] **Step 1: Write the failing tests**

Create `optim/detr_acceleration/tests/test_cudnn_benchmark.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify the import test passes-by-absence**

Run: `python -m pytest optim/detr_acceleration/tests/test_cudnn_benchmark.py -v`
Expected: ERROR — `ModuleNotFoundError: No module named 'optim.detr_acceleration.cudnn_benchmark'`.

- [ ] **Step 3: Create `optim/detr_acceleration/cudnn_benchmark.py`**

```python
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
```

- [ ] **Step 4: Wire `op_configs.py`**

KNOWN_CONFIGS — insert after `"+convbn+amp-backbone",`:

```python
    "+cudnnbench", "+convbn+cudnnbench",
```

Function-top imports in `build_config_model` — add:

```python
    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark
```

Branches (before `if config == "+compile":`):

```python
    if config == "+cudnnbench":
        return wrap_cudnn_benchmark(m), "fp32", "cudnn.benchmark scope", (
            "cudnn autotune, fixed shapes; flag scoped to forward, restored after"
        )

    if config == "+convbn+cudnnbench":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        return wrap_cudnn_benchmark(m), "fp32", (
            "conv+frozenbn fold + cudnn.benchmark"
        ), f"folded {n} pairs; benchmark-mode re-autotunes the folded convs"
```

- [ ] **Step 5: Wire the tool lists**

`run_matrix.py` BASE_CONFIGS — insert after `"+convbn+amp-backbone",`:

```python
    "+cudnnbench", "+convbn+cudnnbench",
```

`profile_ops.py` PROFILED_CONFIGS — same insertion after `"+convbn+amp-backbone",`.

- [ ] **Step 6: Run tests**

Run: `python -m pytest optim/detr_acceleration/tests/test_cudnn_benchmark.py optim/detr_acceleration/tests/test_op_configs.py -v`
Expected: `test_module_import_is_torch_free` PASS, two torch tests SKIP, op_configs guards PASS.

- [ ] **Step 7: Create `optim/detr_acceleration/verify_cudnn_bench.py`**

```python
"""Colab verifier for the cudnn.benchmark scope (technique #6).

Benches baseline / +convbn / +cudnnbench / +convbn+cudnnbench with the Part 1
protocol on the report-protocol 640x640 input, then answers the recovery
hypothesis directly: does benchmark-mode re-autotuning recover the ~3-6 ms
Conv2d regression that the fold introduced (convbn net ~7 ms -> toward
~13 ms)? With --map, validates +convbn+cudnnbench (accept <= 0.3 drop).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_cudnn_bench detr_r50
    python -m optim.detr_acceleration.verify_cudnn_bench detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = ["baseline", "+convbn", "+cudnnbench", "+convbn+cudnnbench"]


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (cudnn.benchmark, technique #6) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    lat = {c: l for c, l, _ in results if l is not None}
    if "+convbn" in lat and "+convbn+cudnnbench" in lat:
        rec = lat["+convbn"]["p50"] - lat["+convbn+cudnnbench"]["p50"]
        print(f"  [verdict] benchmark-mode recovered {rec:+.2f} ms of the "
              f"post-fold conv regression (+convbn {lat['+convbn']['p50']:.2f} "
              f"-> +convbn+cudnnbench {lat['+convbn+cudnnbench']['p50']:.2f} ms p50)")
    if "baseline" in lat and "+cudnnbench" in lat:
        solo = lat["baseline"]["p50"] - lat["+cudnnbench"]["p50"]
        print(f"  [verdict] benchmark-mode alone (no fold): {solo:+.2f} ms vs baseline")

    if run_map:
        report_map(model_name, x, ["+convbn+cudnnbench"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - cudnn benchmark needs a GPU.")
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 8: Local verification**

Run: `python -m pytest optim/detr_acceleration/tests/ -v --ignore=optim/detr_acceleration/tests/test_conv_bn_fold.py --ignore=optim/detr_acceleration/tests/test_amp_fp16.py`
Expected: all PASS (torch tests SKIP). (`test_conv_bn_fold.py` / `test_amp_fp16.py` import torch at module level — Colab-only, excluded locally.)
Run: `python -m py_compile optim/detr_acceleration/cudnn_benchmark.py optim/detr_acceleration/verify_cudnn_bench.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0.

- [ ] **Step 9: Commit**

```
git add optim/detr_acceleration/cudnn_benchmark.py optim/detr_acceleration/verify_cudnn_bench.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_cudnn_benchmark.py
git commit -m "feat(optim): technique #6 forward-scoped cudnn.benchmark (+cudnnbench, +convbn+cudnnbench)"
```

---

### Task 3: Technique #7 — channels-last layout (`+chlast+amp-backbone`)

**Files:**
- Create: `optim/detr_acceleration/channels_last.py`
- Modify: `optim/detr_acceleration/op_configs.py` (KNOWN_CONFIGS + 1 branch)
- Modify: `optim/detr_acceleration/run_matrix.py` (BASE_CONFIGS)
- Modify: `optim/detr_acceleration/profile_ops.py` (PROFILED_CONFIGS)

No new unit test (no pure logic beyond what test_op_configs already guards); local bar is py_compile + the drift-guard test. Colab measures it via the matrix + per-op harness rows (no dedicated verifier — it's a Tier-3 micro lever, one wrapped config).

- [ ] **Step 1: Create `optim/detr_acceleration/channels_last.py`**

```python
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
```

- [ ] **Step 2: Wire `op_configs.py`**

KNOWN_CONFIGS — insert after `"+convbn+cudnnbench",`:

```python
    "+chlast+amp-backbone",
```

Function-top imports in `build_config_model` — add:

```python
    from optim.detr_acceleration.channels_last import (
        apply_channels_last,
        wrap_channels_last_input,
    )
```

Branch (before `if config == "+compile":`):

```python
    if config == "+chlast+amp-backbone":
        paths = scoped_module_paths(type(m).__name__)
        apply_selective_autocast(m, paths)
        apply_channels_last(m)
        return wrap_channels_last_input(m), "fp16-autocast(scoped)", (
            "channels_last + backbone-scoped amp"
        ), (
            f"NHWC weights+input; autocast only {'+'.join(paths)} "
            "(delta vs +amp-backbone isolates the layout effect)"
        )
```

- [ ] **Step 3: Wire the tool lists**

Insert `"+chlast+amp-backbone",` after `"+convbn+cudnnbench",` in `run_matrix.py` BASE_CONFIGS and `profile_ops.py` PROFILED_CONFIGS.

- [ ] **Step 4: Local verification**

Run: `python -m pytest optim/detr_acceleration/tests/test_op_configs.py -v`
Expected: PASS.
Run: `python -m py_compile optim/detr_acceleration/channels_last.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0.

- [ ] **Step 5: Commit**

```
git add optim/detr_acceleration/channels_last.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py
git commit -m "feat(optim): technique #7 channels_last NHWC config (+chlast+amp-backbone, Tier-3)"
```

---

### Task 4: Technique #8 — superfast stack (`+superfast`)

**Files:**
- Create: `optim/detr_acceleration/superfast.py`
- Create: `optim/detr_acceleration/tests/test_superfast.py`
- Create: `optim/detr_acceleration/verify_superfast.py`
- Modify: `optim/detr_acceleration/op_configs.py` (KNOWN_CONFIGS + 1 branch)
- Modify: `optim/detr_acceleration/run_matrix.py` (BASE_CONFIGS + backend label)
- Modify: `optim/detr_acceleration/profile_ops.py` (PROFILED_CONFIGS)

- [ ] **Step 1: Write the failing test**

Create `optim/detr_acceleration/tests/test_superfast.py`:

```python
"""Unit tests for the superfast plan (technique #8). Pure, torch-free, local."""
from optim.detr_acceleration.selective_amp import BACKBONE_PATH, ENCODER_PATH
from optim.detr_acceleration.superfast import DECODER_PATH, superfast_plan


def test_plan_small_models_amp_backbone_compile_whole_head():
    for cls in (
        "DetrForObjectDetection",
        "ConditionalDetrForObjectDetection",
        "DabDetrForObjectDetection",
    ):
        assert superfast_plan(cls) == {
            "amp": [BACKBONE_PATH],
            "compile": [ENCODER_PATH, DECODER_PATH],
        }


def test_plan_deformable_amps_encoder_compiles_decoder_only():
    assert superfast_plan("DeformableDetrForObjectDetection") == {
        "amp": [BACKBONE_PATH, ENCODER_PATH],
        "compile": [DECODER_PATH],
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_superfast.py -v`
Expected: ERROR — `ModuleNotFoundError: No module named 'optim.detr_acceleration.superfast'`.

- [ ] **Step 3: Create `optim/detr_acceleration/superfast.py`**

```python
"""The stacked per-op-winner config — DETR accel technique #8 (+superfast).

The first T4 profile_ops run showed there is no single best config — the right
precision/backend is op-type-dependent. +superfast combines each op-type's
measured winner instead of one blunt config:

  1. conv+FrozenBN fold (#1) — removes ~13.5 ms of FrozenBN everywhere,
  2. backbone-scoped FP16 autocast (#5; + encoder on Deformable) — keeps AMP's
     Conv2d / encoder-GEMM wins, avoids the bs=1 head-Linear regression,
  3. torch.compile (reduce-overhead, FP32) on the transformer head — the
     kernel-launch-bound part where compile wins (#4 finding); the head stays
     FP32 because compile does NOT rescue AMP's cast overhead there,
  4. cudnn.benchmark scope (#6) — re-autotunes the folded convs.

Per-model plan (pure helper superfast_plan, locally tested):
  detr/cond/dab: amp=[model.backbone], compile=[model.encoder, model.decoder]
  deformable:    amp=[model.backbone, model.encoder], compile=[model.decoder]
  (Deformable's encoder is AMP's 3.07x GEMM win, so it is autocast, not
  compiled; +compile+amp already covers the compiled-amp variant there.)

In profile_ops, the compiled head's leaf regions collapse into `fused/other`
(the known +compile attribution artifact); the backbone rows stay attributable.
Lossy: validate via mAP (accept <= 0.3 drop, flag larger).

torch-free at import (superfast_plan is locally unit-tested); the apply path
imports the lever modules lazily and is Colab-verified.
"""
from __future__ import annotations

from typing import Dict, List

from optim.detr_acceleration.selective_amp import (
    BACKBONE_PATH,
    ENCODER_PATH,
    apply_selective_autocast,
    resolve_module,
)

DECODER_PATH = "model.decoder"


def superfast_plan(model_class_name: str) -> Dict[str, List[str]]:
    """Which submodules get AMP and which get compiled, per model class."""
    if "Deformable" in model_class_name:
        return {"amp": [BACKBONE_PATH, ENCODER_PATH], "compile": [DECODER_PATH]}
    return {"amp": [BACKBONE_PATH], "compile": [ENCODER_PATH, DECODER_PATH]}


def apply_superfast(model, *, sample_input):
    """Compose fold + scoped amp + head compile + cudnn-benchmark scope.

    Mutates `model` in place (safe: build_config_model loads a fresh model per
    config) and returns (wrapped_model, notes). The convbn sub-step keeps its
    scale-aware equivalence gate; the stack as a whole is lossy (mAP validates).
    """
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn
    from optim.detr_acceleration.cudnn_benchmark import wrap_cudnn_benchmark
    from optim.detr_acceleration.torch_compile import compile_model

    plan = superfast_plan(type(model).__name__)

    fuse_conv_frozen_bn(model, sample_input=sample_input, atol=1e-4, rtol=1e-3)
    n = getattr(model, "_convbn_folded_pairs", "?")

    apply_selective_autocast(model, plan["amp"])

    for path in plan["compile"]:
        parent_path, _, child = path.rpartition(".")
        parent = resolve_module(model, parent_path) if parent_path else model
        setattr(parent, child, compile_model(getattr(parent, child)))

    notes = (
        f"convbn folded {n} pairs + amp on {'+'.join(plan['amp'])} + "
        f"compile(reduce-overhead, fp32) on {'+'.join(plan['compile'])} + "
        "cudnn.benchmark scope"
    )
    return wrap_cudnn_benchmark(model), notes
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest optim/detr_acceleration/tests/test_superfast.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Wire `op_configs.py`**

KNOWN_CONFIGS — append `"+superfast",` as the LAST entry (after `"+compile+amp",`).

Function-top imports in `build_config_model` — add:

```python
    from optim.detr_acceleration.superfast import apply_superfast
```

Branch (after the `+compile+amp` branch, before the final `raise ValueError`):

```python
    if config == "+superfast":
        bm, notes = apply_superfast(m, sample_input=x)
        return bm, "fp16-autocast(scoped)", (
            "superfast stack (convbn + amp-backbone + compile-head + cudnnbench)"
        ), notes
```

- [ ] **Step 6: Wire the tool lists + backend label**

Append `"+superfast",` as the last entry of `run_matrix.py` BASE_CONFIGS and `profile_ops.py` PROFILED_CONFIGS.

In `run_matrix.py run()`, replace the backend line

```python
                backend = "inductor" if "+compile" in config else "eager"
```

with

```python
                if "+compile" in config:
                    backend = "inductor"
                elif config == "+superfast":
                    backend = "mixed"  # eager amp backbone + inductor head
                else:
                    backend = "eager"
```

- [ ] **Step 7: Create `optim/detr_acceleration/verify_superfast.py`**

```python
"""Colab verifier for the superfast stack (technique #8, +superfast).

Benches baseline, each contributing single lever (+convbn, +amp-backbone,
+convbn+cudnnbench, +compile) and +superfast with the Part 1 protocol on the
report-protocol 640x640 input, then answers the acceptance question directly:
does the stack beat the best single lever?

--map evaluates +superfast mAP (accept <= 0.3 drop). NOTE: the compiled head
is dynamic=False, so the variable-size mAP images trigger recompiles until
dynamo's cache limit, after which it falls back to eager — the mAP number is
still valid, but the pass is slow and mostly exercises eager numerics; the
compile-only numerics are covered by verify_compile --map.

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_superfast detr_r50
    python -m optim.detr_acceleration.verify_superfast detr_r50 --map
"""
from __future__ import annotations

import sys

CONFIGS = [
    "baseline", "+convbn", "+amp-backbone", "+convbn+cudnnbench",
    "+compile", "+superfast",
]


def verify(model_name: str, run_map: bool = False) -> None:
    from optim.detr_acceleration.op_configs import get_input
    from optim.detr_acceleration.verify_common import (
        bench_configs,
        print_table,
        report_map,
    )

    print(f"\n========== {model_name}  (+superfast, technique #8) ==========")
    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    results = bench_configs(model_name, CONFIGS, x)
    print_table(results)

    lat = {c: l for c, l, _ in results if l is not None}
    singles = {c: l for c, l in lat.items() if c not in ("baseline", "+superfast")}
    if singles and "+superfast" in lat:
        best_cfg = min(singles, key=lambda c: singles[c]["p50"])
        best, sf = singles[best_cfg]["p50"], lat["+superfast"]["p50"]
        if sf < best:
            print(f"  [verdict] +superfast ({sf:.2f} ms p50) BEATS the best "
                  f"single lever {best_cfg} ({best:.2f} ms) by {best - sf:.2f} ms")
        else:
            print(f"  [verdict] +superfast ({sf:.2f} ms p50) does NOT beat "
                  f"{best_cfg} ({best:.2f} ms) — investigate before reporting")
    elif "+superfast" not in lat:
        print("  [verdict] +superfast FAILED to build/run - see notes above")

    if run_map:
        report_map(model_name, x, ["+superfast"])


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - the stack needs a GPU.")
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 8: Local verification**

Run: `python -m pytest optim/detr_acceleration/tests/ -v --ignore=optim/detr_acceleration/tests/test_conv_bn_fold.py --ignore=optim/detr_acceleration/tests/test_amp_fp16.py`
Expected: all PASS (torch tests SKIP).
Run: `python -m py_compile optim/detr_acceleration/superfast.py optim/detr_acceleration/verify_superfast.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0.

- [ ] **Step 9: Commit**

```
git add optim/detr_acceleration/superfast.py optim/detr_acceleration/verify_superfast.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_superfast.py
git commit -m "feat(optim): technique #8 superfast stack (+superfast: convbn + amp-backbone + compile-head + cudnnbench)"
```

---

### Task 5: Notebook 05 — sections for #5–#8

**Files:**
- Create (temporary, not committed): `c:\tmp\edit_nb05.py`
- Modify: `utils/notebooks/05_run_optim_experiments.ipynb`

Edit ONLY via the Python script below (never a heredoc). Cell indices may have
shifted — the script locates cells by content, asserts every anchor is found
exactly once, and fails loudly otherwise.

- [ ] **Step 1: Write `c:\tmp\edit_nb05.py`**

```python
"""Insert technique #5-#8 sections into notebook 05 and refresh status cells."""
import json
from pathlib import Path

NB = Path(r"c:\Users\trash\ProjectDSAI2026_2\utils\notebooks\05_run_optim_experiments.ipynb")
nb = json.loads(NB.read_text(encoding="utf-8"))
cells = nb["cells"]


def md(lines):
    return {"cell_type": "markdown", "metadata": {},
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def code(lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [],
            "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}


def find_one(pred, what):
    hits = [i for i, c in enumerate(cells) if pred("".join(c["source"]))]
    assert len(hits) == 1, f"{what}: expected 1 hit, got {hits}"
    return hits[0]


def replace_in_cell(idx, old, new, what):
    src = "".join(cells[idx]["source"])
    assert src.count(old) == 1, f"{what}: anchor not unique/found in cell {idx}"
    src = src.replace(old, new)
    lines = src.split("\n")
    cells[idx]["source"] = [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


# ---- 1. new sections, inserted before the "## Benchmark matrix" cell ----
anchor = find_one(lambda s: s.startswith("## Benchmark matrix"), "matrix section")

new_cells = [
    md([
        "## Technique #5 - Backbone-scoped AMP (`+amp-backbone`)",
        "",
        "**Per-op T4 finding (the lever's justification):** full-model `+amp` wins on the",
        "backbone Conv2d (detr 1.6x, deformable 2.05x) and on Deformable's encoder Linear",
        "(3.07x - the ~13k multi-scale-token GEMMs) but **REGRESSES the transformer-head",
        "Linear 0.50-0.67x (-4 to -12 ms)** at bs=1 - FP16 cast overhead beats the",
        "Tensor-Core benefit on tiny decoder matmuls.",
        "",
        "`selective_amp.apply_selective_autocast` patches only `model.backbone` (plus",
        "`model.encoder` on Deformable) to run under fp16 autocast and casts the outputs",
        "back to FP32 at the boundary; the head stays FP32 eager. Configs: `+amp-backbone`,",
        "`+convbn+amp-backbone` (ablation = superfast minus head-compile).",
        "Lossy: validate via mAP (`--map`, accept <= 0.3 drop).",
    ]),
    code([
        "!python -m optim.detr_acceleration.verify_amp_backbone detr_r50 conditional_detr_r50 dab_detr_r50 deformable_detr_r50",
        "# add --map to validate mAP (slow: 2000-image subset per config)",
    ]),
    md([
        "## Technique #6 - Forward-scoped `cudnn.benchmark` (`+cudnnbench`)",
        "",
        "**Per-op T4 finding:** `+convbn` folds FrozenBN to ~0 (~13.5-14 ms on all 4 models)",
        "but **Conv2d rises ~3-6 ms** - cuDNN appears to pick a worse conv algorithm once",
        "folding changes the weights, halving the net saving (13.5 -> 7 ms).",
        "`torch.backends.cudnn.benchmark=True` re-autotunes per conv shape (ours are fixed).",
        "",
        "The flag is process-global, so `cudnn_benchmark.wrap_cudnn_benchmark` scopes it to",
        "the wrapped forward (set -> run -> restore in `finally`) - it cannot leak into other",
        "matrix configs. Configs: `+cudnnbench` (control, no fold), `+convbn+cudnnbench`",
        "(the recovery hypothesis: convbn net toward ~13 ms).",
    ]),
    code([
        "!python -m optim.detr_acceleration.verify_cudnn_bench detr_r50",
        "# all 4: !python -m optim.detr_acceleration.verify_cudnn_bench detr_r50 conditional_detr_r50 dab_detr_r50 deformable_detr_r50",
    ]),
    md([
        "## Technique #7 - channels_last NHWC (`+chlast+amp-backbone`, Tier-3)",
        "",
        "FP16 convolutions hit full Tensor-Core throughput with NHWC layouts (no internal",
        "transposes; Tier-3 roadmap claims +5-15% backbone). `channels_last.py` converts the",
        "model's 4D weights and the input per forward. Measured as `+chlast+amp-backbone` so",
        "the delta vs `+amp-backbone` isolates the layout effect.",
        "",
        "No dedicated verifier - it lands as one row in the matrix and the per-op harness",
        "(both below). Judgment addition per the per-op data: backbone Conv2d is exactly",
        "where AMP wins, and NHWC is the layout that maximizes that win.",
    ]),
    md([
        "## Technique #8 - The superfast stack (`+superfast`)",
        "",
        "**The headline per-op result was that no single config wins everywhere** - so this",
        "config combines each op-type's measured winner:",
        "",
        "1. conv+FrozenBN fold (#1) - removes ~13.5 ms of FrozenBN,",
        "2. backbone-scoped FP16 autocast (#5; + encoder on Deformable),",
        "3. `torch.compile` (reduce-overhead, **FP32**) on the transformer head - compile",
        "   does not rescue AMP's cast overhead there, so the head stays FP32,",
        "4. `cudnn.benchmark` scope (#6) - re-autotunes the folded convs.",
        "",
        "detr/cond/dab: amp=backbone, compile=encoder+decoder. deformable: amp=backbone+",
        "encoder, compile=decoder. The verifier reports whether the stack beats the best",
        "single lever. In the per-op harness the compiled head collapses into `fused/other`",
        "(known compile artifact) - read wall-clock from the matrix.",
    ]),
    code([
        "!python -m optim.detr_acceleration.verify_superfast detr_r50",
        "# all 4: !python -m optim.detr_acceleration.verify_superfast detr_r50 conditional_detr_r50 dab_detr_r50 deformable_detr_r50",
        "# add --map to validate mAP (slow; compiled head recompiles/falls back per shape)",
    ]),
]
cells[anchor:anchor] = new_cells

# ---- 2. status cell: new rows + renumber next-up levers ----
status = find_one(lambda s: s.startswith("## Status & roadmap"), "status cell")
replace_in_cell(
    status,
    "| #3 | MSDA CUDA kernel (`verify_msda`) | ⏳ Colab |",
    "| #3 | MSDA CUDA kernel (`verify_msda`) | ⏳ Colab |\n"
    "| #5 | Backbone-scoped AMP (`+amp-backbone`) | ⏳ Colab |\n"
    "| #6 | cudnn.benchmark scope (`+cudnnbench`, `+convbn+cudnnbench`) | ⏳ Colab |\n"
    "| #7 | channels_last (`+chlast+amp-backbone`) | ⏳ Colab |\n"
    "| #8 | superfast stack (`+superfast`) | ⏳ Colab |",
    "status rows",
)
replace_in_cell(status, "- **#5 CUDA graphs**", "- **#9 CUDA graphs**", "renumber cuda graphs")
replace_in_cell(status, "- **#6 TensorRT**", "- **#10 TensorRT**", "renumber tensorrt")
replace_in_cell(
    status,
    "- **Tier 3 (micro):** channels_last+FP16, cudnn.benchmark, inference_mode, consistent postproc\n  placement, static half() vs autocast.",
    "- **Tier 3 (micro):** inference_mode, consistent postproc placement, static half() vs\n  autocast (channels_last and cudnn.benchmark landed as #7 / #6).",
    "tier3 line",
)

# ---- 3. profile_ops cell comment: reflect the grown config list ----
prof = find_one(lambda s: "profile_ops" in s and s.lstrip().startswith("# One pass"), "profile_ops cell")
replace_in_cell(
    prof,
    "# One pass profiles every config (baseline/+convbn/+amp/+convbn+amp/+compile/+compile+amp)",
    "# One pass profiles every config in profile_ops.PROFILED_CONFIGS (now also\n"
    "# +amp-backbone / +convbn+amp-backbone / +cudnnbench / +convbn+cudnnbench /\n"
    "# +chlast+amp-backbone / +superfast)",
    "profile_ops comment",
)

# ---- 4. roadmap cell: new landed rows, renumber CUDA graphs ----
road = find_one(lambda s: s.startswith("## Roadmap - remaining levers"), "roadmap cell")
replace_in_cell(
    road,
    "| 5 | CUDA Graphs (manual) | launch overhead, static 640x640 bs=1 | stretch, not started |",
    "| 5 | Backbone-scoped AMP (+amp-backbone) | bs=1 head-Linear fp16 regression | **landed** |\n"
    "| 6 | cudnn.benchmark scope | ~6 ms post-fold conv algo regression | **landed** |\n"
    "| 7 | channels_last (+chlast+amp-backbone) | NHWC tensor-core layout for fp16 convs | **landed** |\n"
    "| 8 | superfast stack | combine each op-type's winner | **landed** |\n"
    "| 9 | CUDA Graphs (manual) | launch overhead, static 640x640 bs=1 | stretch, not started |",
    "roadmap rows",
)

NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print(f"OK: {len(new_cells)} cells inserted before old index {anchor}; total {len(cells)} cells")
```

NOTE: before running, check the notebook's current JSON formatting (`indent`, trailing newline, `ensure_ascii`) and match it in the `write_text` call so the diff stays minimal — inspect `git diff --stat` after running and eyeball a few hunks.

- [ ] **Step 2: Run the script**

Run: `python -X utf8 c:\tmp\edit_nb05.py`
Expected: `OK: 6 cells inserted ...`

- [ ] **Step 3: Validate the notebook JSON**

Run: `python -X utf8 -c "import json; nb=json.load(open(r'utils/notebooks/05_run_optim_experiments.ipynb',encoding='utf-8')); print('cells:', len(nb['cells']))"`
Expected: prints the new cell count (40 + 6 = 46), no exception.

- [ ] **Step 4: Commit**

```
git add utils/notebooks/05_run_optim_experiments.ipynb
git commit -m "docs(optim): notebook 05 sections for techniques #5-#8 (+ status/roadmap refresh)"
```

---

### Task 6: CLAUDE.md disk update + final verification

**Files:**
- Modify: `CLAUDE.md` (on disk ONLY — never `git add`)

- [ ] **Step 1: Update the "DETR acceleration" section of CLAUDE.md**

Using the Edit tool (CLAUDE.md is untracked; just edit the file):

1. In the intro sentence listing the verifiers, change `optim.detr_acceleration.{verify_convbn,verify_amp,verify_compile,run_matrix,profile_ops}` to `optim.detr_acceleration.{verify_convbn,verify_amp,verify_compile,verify_amp_backbone,verify_cudnn_bench,verify_superfast,run_matrix,profile_ops}`.

2. After the `profile_ops.py` bullet, add four bullets:

```markdown
- **`selective_amp.py` (technique #5, ⏳ Colab):** `apply_selective_autocast(model, paths)` patches the scoped submodules' forwards in place (autocast fp16 region + recursive fp32 boundary cast — without the cast, fp16 features meet the fp32 head Linear → the documented dtype clash). `scoped_module_paths`: `model.backbone` everywhere, + `model.encoder` on Deformable (its 3.07× encoder-GEMM AMP win). In-place is safe because `build_config_model` loads a fresh model per config; `profile_ops` needs no unwrap (bare HF model returned). Configs `+amp-backbone`, `+convbn+amp-backbone` (= superfast minus head-compile, the ablation row). Built to kill full-`+amp`'s −10 to −12 ms bs=1 head-Linear regression while keeping the backbone Conv2d / Deformable encoder wins. Lossy → mAP validates.
- **`cudnn_benchmark.py` (technique #6, ⏳ Colab):** `wrap_cudnn_benchmark(model)` — forward-scoped `torch.backends.cudnn.benchmark=True` (save → set → run → restore in `finally`), because the flag is process-global and would otherwise leak into later matrix cells (the MSDA class of bug, cheaply toggleable). The autotune cache persists but is only consulted while the flag is on. Configs `+cudnnbench` (control) and `+convbn+cudnnbench` (the hypothesis: re-autotuning recovers the ~3–6 ms post-fold Conv2d algo regression → convbn net toward ~13 ms). Autotune is absorbed by warmup.
- **`channels_last.py` (technique #7, Tier-3, ⏳ Colab):** NHWC weights (`model.to(memory_format=channels_last)`) + per-forward input conversion wrapper. Config `+chlast+amp-backbone` — the delta vs `+amp-backbone` isolates the layout effect. **Judgment addition (not in the original list):** the per-op data shows backbone Conv2d is exactly where AMP wins, and NHWC is the layout that maximizes FP16 conv Tensor-Core throughput; ~30 lines on the existing seam, so measure it now rather than leave Tier-3 speculative.
- **`superfast.py` (technique #8, ⏳ Colab):** `apply_superfast` = convbn fold (keeps its exact-equivalence gate) + backbone-scoped AMP (#5) + `torch.compile(reduce-overhead, fp32)` on the head (encoder+decoder for detr/cond/dab; decoder-only for Deformable, whose encoder is AMP-scoped) + cudnn-benchmark scope (#6). Submodule compile = `setattr(parent, name, compile_model(sub))`; a compile failure on one model is recorded in `notes`, never fatal. In the per-op harness the compiled head collapses into `fused/other` (known artifact) — read `+superfast` wall-clock from `run_matrix`. `verify_superfast` answers "does the stack beat the best single lever". mAP via `--map` (slow: the dynamic=False head recompiles then falls back to eager on the variable-size mAP images).
```

3. Add to the technique-#4 sentence about config lists: nothing (the KNOWN_CONFIGS guard is described next). After the `op_configs.py` bullet's last sentence, append: `op_configs now also exports KNOWN_CONFIGS (torch-free) and tests/test_op_configs.py locally guards that run_matrix.BASE_CONFIGS / profile_ops.PROFILED_CONFIGS ⊆ KNOWN_CONFIGS.`

4. In "Status & remaining roadmap (Part 2)": add the four new levers to the **Landed** list (all ⏳ Colab T4 confirmation), renumber "**#5 CUDA graphs**" → "**#9 CUDA graphs**" and "**#6 TensorRT**" → "**#10 TensorRT**" in the **Next** list, and in Tier-3 remove `to(memory_format=torch.channels_last)` + FP16 and `cudnn.benchmark=True` (now landed as #7/#6).

5. In "Data-driven next steps (ranked...)": mark item 1 (backbone-only AMP) and item 3 (convbn + cudnn.benchmark) as **implemented (⏳ T4)**, item 5 (superfast recipe) as **implemented as `+superfast` (⏳ T4)**; items 2 (run MSDA) and 4 (confirm compile wall-clock) stay as user-run actions.

- [ ] **Step 2: Final local verification sweep**

Run: `python -m pytest optim/detr_acceleration/tests/ -v --ignore=optim/detr_acceleration/tests/test_conv_bn_fold.py --ignore=optim/detr_acceleration/tests/test_amp_fp16.py`
Expected: all PASS (torch-dependent tests SKIP).
Run: `python -m py_compile optim/detr_acceleration/selective_amp.py optim/detr_acceleration/cudnn_benchmark.py optim/detr_acceleration/channels_last.py optim/detr_acceleration/superfast.py optim/detr_acceleration/verify_common.py optim/detr_acceleration/verify_amp_backbone.py optim/detr_acceleration/verify_cudnn_bench.py optim/detr_acceleration/verify_superfast.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0.
Run: `git status` — confirm CLAUDE.md shows as untracked/not staged and nothing unexpected is staged.

- [ ] **Step 3: No commit for CLAUDE.md**

CLAUDE.md stays untracked by design. Nothing to commit in this task (the notebook
commit in Task 5 was the last one).

---

## Colab T4 run commands (hand to the user after each lever lands)

After Task 1 (technique #5):
```
!python -m optim.detr_acceleration.verify_amp_backbone detr_r50 conditional_detr_r50 dab_detr_r50 deformable_detr_r50
!python -m optim.detr_acceleration.profile_ops          # per-op deltas incl. +amp-backbone
!python -m optim.detr_acceleration.run_matrix           # wall-clock matrix
```
After Task 2 (technique #6): `!python -m optim.detr_acceleration.verify_cudnn_bench detr_r50` (then all 4), plus profile_ops/run_matrix as above.
After Task 4 (technique #8): `!python -m optim.detr_acceleration.verify_superfast detr_r50` (then all 4, `--map` on at least one model).
profile_ops/run_matrix once at the end cover ALL configs in one pass each.
