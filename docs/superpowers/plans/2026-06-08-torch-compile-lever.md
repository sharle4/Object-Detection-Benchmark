# Technique #4 — torch.compile lever — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `torch.compile` acceleration lever (`+compile` and `+compile+amp` configs) that plugs into the existing matrix and per-op harness via the shared `op_configs` seam, plus a Colab verifier.

**Architecture:** A thin `torch_compile.compile_model()` wrapper; two new branches in `op_configs.build_config_model`; the two config strings appended to `run_matrix.BASE_CONFIGS` and `profile_ops.PROFILED_CONFIGS`; and a `verify_compile.py` mirroring `verify_amp.py`. torch imported lazily everywhere so the pure helpers/tests stay torch-free. Local bar is `py_compile` + the unchanged `test_run_matrix.py`; correctness is Colab-verified.

**Tech Stack:** Python 3.14 (local), PyTorch `torch.compile` / inductor (Colab T4), pytest.

---

## File structure

- **Create** `optim/detr_acceleration/torch_compile.py` — `compile_model(model, *, mode, fullgraph, dynamic)`. Lazy torch import. One responsibility: produce the compiled module.
- **Modify** `optim/detr_acceleration/op_configs.py` — two new branches (`+compile`, `+compile+amp`) in `build_config_model`, before the final `raise ValueError`.
- **Modify** `optim/detr_acceleration/run_matrix.py` — append the two configs to `BASE_CONFIGS` (line 46).
- **Modify** `optim/detr_acceleration/profile_ops.py` — append the two configs to `PROFILED_CONFIGS` (line 160).
- **Create** `optim/detr_acceleration/verify_compile.py` — Colab verifier (baseline vs +compile vs +compile+amp latency, optional `--map`).

---

## Task 1: `torch_compile.compile_model`

**Files:**
- Create: `optim/detr_acceleration/torch_compile.py`

Torch-dependent (compile needs a GPU to be meaningful); local bar is `py_compile`. No local unit test.

- [ ] **Step 1: Write the module**

Create `optim/detr_acceleration/torch_compile.py`:

```python
"""torch.compile - DETR accel technique #4.

Part 1 finding (the lever's justification): at batch-size 1 on a T4 the DETR
family is kernel-launch-bound - many small CUDA kernels, each with launch +
Python dispatch overhead, on an otherwise idle GPU. torch.compile with
mode="reduce-overhead" fuses kernels and captures CUDA graphs to collapse that
launch overhead, which is exactly the bottleneck this targets.

  - fullgraph=False: HF DETR models have graph breaks (Python control flow,
    data-dependent ops); tolerate them and run partial graphs instead of erroring.
  - dynamic=False: the benchmark input is static 640x640 bs=1, so specialise.
  - The FIRST call compiles (tens of seconds); the Part 1 protocol's 50-iter
    warmup absorbs it, so the timed 1000 iters measure the warm/compiled path.

torch.compile is numerically near-equivalent but inductor may reorder fp ops, so
there is no exact-equivalence assert (unlike conv+BN fold); correctness is
checked downstream via mAP (accept <= 0.3 drop, flag larger).
"""
from __future__ import annotations


def compile_model(model, *, mode: str = "reduce-overhead",
                  fullgraph: bool = False, dynamic: bool = False):
    """Return torch.compile(model, ...) with the DETR-tuned defaults.

    Returns the OptimizedModule, which is callable exactly like `model` - so
    utils.loop_bench.benchmark_inference and the profiler consume it unchanged.
    """
    import torch

    return torch.compile(model, mode=mode, fullgraph=fullgraph, dynamic=dynamic)
```

- [ ] **Step 2: Verify it compiles**

Run: `python -m py_compile optim/detr_acceleration/torch_compile.py`
Expected: no output, exit 0.

- [ ] **Step 3: Commit**

```bash
git add optim/detr_acceleration/torch_compile.py
git commit -m "feat(optim): torch_compile.compile_model - technique #4 lever

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: Wire `+compile` / `+compile+amp` into `op_configs`

**Files:**
- Modify: `optim/detr_acceleration/op_configs.py`

- [ ] **Step 1: Add the two branches**

In `optim/detr_acceleration/op_configs.py`, in `build_config_model`, insert these two branches immediately BEFORE the final `raise ValueError(f"unknown config: {config}")` line (currently line 93). Add a lazy import of `compile_model` alongside the existing lazy imports at the top of the function (next to `from optim.detr_acceleration.amp_fp16 import AutocastWrapper`):

First, extend the function's lazy-import block. Find:
```python
    import torch  # noqa: F401
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn
```
and add one line so it reads:
```python
    import torch  # noqa: F401
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn
    from optim.detr_acceleration.torch_compile import compile_model
```

Then insert before `raise ValueError(...)`:
```python
    if config == "+compile":
        return compile_model(m), "fp32", "torch.compile reduce-overhead", (
            "torch.compile(mode=reduce-overhead, fullgraph=False, dynamic=False); "
            "first call compiles, absorbed by warmup"
        )

    if config == "+compile+amp":
        return AutocastWrapper(compile_model(m), dtype=torch.float16), "fp16-autocast", (
            "torch.compile reduce-overhead + amp autocast"
        ), "compiled graph run under fp16 autocast (stacked)"
```

- [ ] **Step 2: Verify**

Run: `python -m py_compile optim/detr_acceleration/op_configs.py`
Expected: no output, exit 0.

Run: `python -m pytest optim/detr_acceleration/tests/test_run_matrix.py -q`
Expected: PASS (5 tests — build_config_model isn't exercised by these torch-free tests, but confirm no import-time breakage).

- [ ] **Step 3: Commit**

```bash
git add optim/detr_acceleration/op_configs.py
git commit -m "feat(optim): op_configs branches for +compile and +compile+amp

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: Add the configs to both tools' config lists

**Files:**
- Modify: `optim/detr_acceleration/run_matrix.py` (line 46)
- Modify: `optim/detr_acceleration/profile_ops.py` (line 160)

- [ ] **Step 1: Extend `BASE_CONFIGS`**

In `optim/detr_acceleration/run_matrix.py`, change:
```python
BASE_CONFIGS = ["baseline", "+convbn", "+amp", "+convbn+amp"]
```
to:
```python
BASE_CONFIGS = ["baseline", "+convbn", "+amp", "+convbn+amp", "+compile", "+compile+amp"]
```

- [ ] **Step 2: Extend `PROFILED_CONFIGS`**

In `optim/detr_acceleration/profile_ops.py`, change:
```python
PROFILED_CONFIGS = ["+convbn", "+amp", "+convbn+amp"]
```
to:
```python
PROFILED_CONFIGS = ["+convbn", "+amp", "+convbn+amp", "+compile", "+compile+amp"]
```

- [ ] **Step 3: Verify**

Run: `python -m py_compile optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py`
Expected: exit 0.

Run: `python -m pytest optim/detr_acceleration/tests/ -q`
Expected: the torch-free tests pass (test_run_matrix.py 5/5, test_profile_ops.py 9/9); torch-importing tests behave as they already do locally.

- [ ] **Step 4: Commit**

```bash
git add optim/detr_acceleration/run_matrix.py optim/detr_acceleration/profile_ops.py
git commit -m "feat(optim): include +compile/+compile+amp in matrix and per-op configs

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: `verify_compile.py` Colab verifier

**Files:**
- Create: `optim/detr_acceleration/verify_compile.py`

Torch-dependent; local bar is `py_compile`. Mirrors `verify_amp.py` structure.

- [ ] **Step 1: Write the verifier**

Create `optim/detr_acceleration/verify_compile.py`:

```python
"""Colab verifier for torch.compile on a real DETR-family model.

Benchmarks three configs with the Part 1 protocol (50 warmup + 1000 iters,
torch.cuda.Event): baseline FP32, +compile (reduce-overhead), +compile+amp.
The 50-iter warmup absorbs the one-time compilation. With --map, reports each
config's mAP vs the FP32 baseline (flagging a drop > 0.3).

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_compile detr_r50
    python -m optim.detr_acceleration.verify_compile detr_r50 --map
"""
from __future__ import annotations

import importlib
import sys

import torch

from optim.detr_acceleration.amp_fp16 import AutocastWrapper
from optim.detr_acceleration.torch_compile import compile_model

MAP_DROP_TOL = 0.3  # accept up to this absolute mAP drop vs FP32 baseline


def _load_model(model_name: str) -> torch.nn.Module:
    return importlib.import_module(f"models.detr.{model_name}.load").load_model()


def _get_input():
    from optim.detr_acceleration.op_configs import get_input

    return get_input()


def _bench(model, x):
    from utils.loop_bench import benchmark_inference

    return benchmark_inference(model, x, n_warmup=50, n_iters=1000)


def _maybe_map(model):
    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(model, ds, output_adapter=detr_adapter)["mAP"]


def verify(model_name: str, run_map: bool = False) -> dict:
    print(f"\n========== {model_name}  (torch.compile) ==========")
    x, src = _get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}  device={x.device}")
    out = {"model": model_name, "input_source": src, "configs": {}}

    # --- baseline FP32 ---
    m = _load_model(model_name)
    lat_base = _bench(m, x)
    out["configs"]["baseline_fp32"] = {"lat": lat_base}
    print(f"[baseline fp32] mean={lat_base['mean_ms']:.2f}ms p95={lat_base['p95']:.2f}ms "
          f"fps={lat_base['fps']:.1f}")

    # --- +compile (reduce-overhead) ---
    try:
        cm = compile_model(_load_model(model_name))
        lat_c = _bench(cm, x)
        out["configs"]["compile"] = {"lat": lat_c}
        sp = lat_base["mean_ms"] / lat_c["mean_ms"]
        print(f"[+compile     ] mean={lat_c['mean_ms']:.2f}ms p95={lat_c['p95']:.2f}ms "
              f"fps={lat_c['fps']:.1f}  ({sp:.3f}x)")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[+compile     ] FAILED -> {msg}")
        out["configs"]["compile"] = {"error": msg}

    # --- +compile+amp ---
    try:
        cam = AutocastWrapper(compile_model(_load_model(model_name)), dtype=torch.float16)
        lat_ca = _bench(cam, x)
        out["configs"]["compile_amp"] = {"lat": lat_ca}
        sp = lat_base["mean_ms"] / lat_ca["mean_ms"]
        print(f"[+compile+amp ] mean={lat_ca['mean_ms']:.2f}ms p95={lat_ca['p95']:.2f}ms "
              f"fps={lat_ca['fps']:.1f}  ({sp:.3f}x)")
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        print(f"[+compile+amp ] FAILED -> {msg}")
        out["configs"]["compile_amp"] = {"error": msg}

    if run_map:
        _validate_map(model_name, out)
    return out


def _validate_map(model_name, out):
    print("[mAP] evaluating (2000-image subset) - this is slow...")
    map_base = _maybe_map(_load_model(model_name))
    out["configs"]["baseline_fp32"]["mAP"] = map_base
    print(f"[mAP] baseline fp32: {map_base:.4f}")

    try:
        cm = compile_model(_load_model(model_name))
        map_c = _maybe_map(cm)
        drop = map_base - map_c
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["compile"]["mAP"] = map_c
        print(f"[mAP] +compile    : {map_c:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()

    try:
        cam = AutocastWrapper(compile_model(_load_model(model_name)), dtype=torch.float16)
        map_ca = _maybe_map(cam)
        drop = map_base - map_ca
        flag = "  <-- FLAG: drop > 0.3" if drop > MAP_DROP_TOL else ""
        out["configs"]["compile_amp"]["mAP"] = map_ca
        print(f"[mAP] +compile+amp: {map_ca:.4f}  (drop {drop:+.4f}){flag}")
    except Exception:  # noqa: BLE001
        import traceback; traceback.print_exc()


def main(argv):
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - torch.compile reduce-overhead needs a GPU; "
              "numbers not comparable.")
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

- [ ] **Step 2: Verify it compiles**

Run: `python -m py_compile optim/detr_acceleration/verify_compile.py`
Expected: exit 0.

- [ ] **Step 3: Commit**

```bash
git add optim/detr_acceleration/verify_compile.py
git commit -m "feat(optim): verify_compile - Colab verifier for torch.compile

baseline vs +compile vs +compile+amp latency (50-iter warmup absorbs compile),
optional --map accuracy check (flag drop > 0.3). Mirrors verify_amp.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: Notebook 05 section + roadmap + CLAUDE.md

**Files:**
- Modify: `utils/notebooks/05_run_optim_experiments.ipynb`
- Modify: `CLAUDE.md` (untracked/local — update on disk, do NOT git-add)

Edit the notebook with a Python script (NOT a heredoc — per the CLAUDE.md gotcha that heredocs mangle `\n`). Build cell source as a list of plain line-strings.

- [ ] **Step 1: Add a "Technique #4 - torch.compile" markdown + run cell to notebook 05**

Insert, immediately before the "Benchmark matrix" markdown cell (the one whose source starts with "## Benchmark matrix"), two new cells:

A markdown cell with id `compile-md-header`, source lines:
```
## Technique #4 - torch.compile (reduce-overhead)

**Part 1 finding:** at bs=1 the T4 is kernel-launch-bound - many small kernels with
launch + dispatch overhead on an idle GPU. `torch.compile(mode="reduce-overhead")`
(`optim/detr_acceleration/torch_compile.py`) fuses kernels and captures CUDA graphs to
remove that overhead. `fullgraph=False` tolerates HF DETR graph breaks; `dynamic=False`
since the input is static 640x640 bs=1. The first call compiles (tens of seconds),
absorbed by the protocol's 50-iter warmup. Lossy only via inductor fp reordering -
validate with `--map` (accept <= 0.3 drop).

The matrix and per-op harness below now include `+compile` / `+compile+amp`; compiled
configs show a large `fused/other` in the op-deltas (compile collapses the per-module
kernels the leaf-hooks tag - the expected, honest outcome).
```

A code cell with id `compile-run`, source lines:
```
!python -m optim.detr_acceleration.verify_compile detr_r50      # one model first
```

- [ ] **Step 2: Update the roadmap cell**

In the roadmap markdown cell (last cell, contains "## Roadmap"), change the technique #4 row from:
```
| 4 | torch.compile (reduce-overhead) | kernel-launch overhead, bs=1 | queued, not started |
```
to:
```
| 4 | torch.compile (reduce-overhead) | kernel-launch overhead, bs=1 | **landed** |
```

- [ ] **Step 3: Validate the notebook JSON**

Run:
```bash
python -c "import json,nbformat; nbformat.read('utils/notebooks/05_run_optim_experiments.ipynb', as_version=4); print('nbformat OK')"
```
Expected: `nbformat OK`.

- [ ] **Step 4: Update CLAUDE.md (local only, not committed)**

In `CLAUDE.md`, under the DETR-acceleration section, add a bullet after the `amp_fp16.py` bullet:
```
- **`torch_compile.py` (technique #4):** `compile_model(model, *, mode="reduce-overhead", fullgraph=False, dynamic=False)` returns `torch.compile(...)` for the bs=1 kernel-launch bottleneck. Two configs in `op_configs`: `+compile` (fp32) and `+compile+amp` (compiled graph under fp16 autocast). First call compiles (tens of seconds) — **absorbed by the 50-iter warmup**, so timed iters measure the warm path; `reduce-overhead` uses CUDA-graph capture (needs the stable fixed-input pointer — satisfied). `fullgraph=False` tolerates HF DETR graph breaks; Deformable may hard-fail/not speed up — recorded in `notes`, never fatal. Lossy via inductor fp reordering — **no equivalence assert**, validate via mAP (≤0.3 drop). In the per-op harness compiled configs surface as a large **`fused/other`** (compile collapses the leaf-module kernels) — expected, not a bug. `verify_compile.py` is the Colab verifier.
```

Do NOT run `git add CLAUDE.md` (it is gitignored/untracked by team convention).

- [ ] **Step 5: Commit (notebook only)**

```bash
git add utils/notebooks/05_run_optim_experiments.ipynb
git commit -m "docs(optim): notebook 05 technique #4 section + roadmap (compile landed)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: Colab verification (manual — requires T4)

**Files:** none (manual run on Colab T4).

- [ ] **Step 1:** `!python -m optim.detr_acceleration.verify_compile detr_r50` — confirm `+compile` < baseline and `+compile+amp` is fastest (or a clean recorded failure).
- [ ] **Step 2:** `!python -m optim.detr_acceleration.run_matrix detr_r50` — confirm the CSV gains `+compile`/`+compile+amp` rows.
- [ ] **Step 3:** `!python -m optim.detr_acceleration.profile_ops detr_r50` — confirm compiled configs show a large `fused/other` row (expected); eager configs unchanged.
- [ ] **Step 4 (optional):** `--map` on verify_compile to confirm accuracy within 0.3 of baseline.

---

## Self-review notes

- **Spec coverage:** lever module (Task 1), op_configs branches (Task 2), both config lists (Task 3), verifier (Task 4), notebook/roadmap/CLAUDE.md (Task 5), Colab gate (Task 6). All spec sections mapped.
- **Type consistency:** `compile_model` returns a callable module consumed identically by `benchmark_inference`, the profiler, and `AutocastWrapper`. The `+compile`/`+compile+amp` strings are identical across op_configs, BASE_CONFIGS, PROFILED_CONFIGS, and verify_compile. op_configs branches return the 4-tuple `(model, precision, optimization, notes)` matching the existing branches.
- **No placeholders:** every code step is complete and runnable.
