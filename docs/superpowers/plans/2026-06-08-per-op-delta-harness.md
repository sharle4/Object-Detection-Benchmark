# Per-op acceleration-delta harness — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `optim/detr_acceleration/profile_ops.py` — a harness that reports per-op-type (Conv2d / FrozenBatchNorm2d / ReLU / Linear / …) latency deltas under each optimization config, with a `fused/other` bucket for unattributed kernels and a ranked leaderboard markdown.

**Architecture:** Refactor the `config → model` mapping out of `run_matrix.py` into a shared `op_configs.py` so both the whole-model matrix and the new per-op harness agree on what `+amp`/`+convbn` mean. `profile_ops.py` tags each leaf module with a `torch.profiler.record_function("optype::ClassName")` region, runs the profiler, aggregates `self_device_time` per op-type, diffs each config against baseline, and writes a CSV + leaderboard MD. All pure helpers (aggregate / diff / rank / write) are torch-free and unit-tested locally; the profiler path imports torch lazily and is Colab-verified.

**Tech Stack:** Python 3.14 (local), PyTorch ≥2.4 `torch.profiler` (Colab T4), pytest. Mirrors the existing `run_matrix.py` lazy-import + pure-helper conventions.

---

## File structure

- **Create** `optim/detr_acceleration/op_configs.py` — shared `build_config_model(model_name, config, x)` + `DEFAULT_MODELS` + `_loader`. Torch imported lazily inside the function. Single source of truth for "what each config does"; #3/#4/#5 add one branch here later.
- **Modify** `optim/detr_acceleration/run_matrix.py` — import `build_config_model` / `DEFAULT_MODELS` from `op_configs`; delete the local `_build_config_model`, `_loader`, `DEFAULT_MODELS`. Behavior-preserving (guarded by the existing `test_run_matrix.py`).
- **Create** `optim/detr_acceleration/profile_ops.py` — pure helpers (`aggregate_optypes`, `diff_ops`, `rank_leaderboard`, `write_op_csv`, `OP_COLUMNS`) + the torch profiler path (`profile_optypes`, `_tag_leaves`, `run`, `main`).
- **Create** `optim/detr_acceleration/tests/test_profile_ops.py` — local torch-free unit tests for the pure helpers.

---

## Task 1: Extract the shared `op_configs` builder (refactor)

**Files:**
- Create: `optim/detr_acceleration/op_configs.py`
- Modify: `optim/detr_acceleration/run_matrix.py`

Behavior-preserving extraction. No new test; the guard is the existing `test_run_matrix.py` + `py_compile`.

- [ ] **Step 1: Create `op_configs.py` with the moved builder**

Create `optim/detr_acceleration/op_configs.py` with the *exact* body currently in `run_matrix._build_config_model`, renamed to `build_config_model`, plus the `_loader` helper and `DEFAULT_MODELS` it needs:

```python
"""Shared (config string -> model) mapping for the DETR acceleration tooling.

Single source of truth for what each optimization config *does*: both the
whole-model matrix (run_matrix.py) and the per-op delta harness
(profile_ops.py) import build_config_model from here, so "+amp means
AutocastWrapper fp16" is defined once. Future techniques (#3 MSDA,
#4 torch.compile, #5 CUDA graphs) each add ONE branch below.

torch and the technique modules are imported lazily inside build_config_model,
so importing this module is torch-free.
"""
from __future__ import annotations

from typing import Callable

DEFAULT_MODELS = [
    "detr_r50", "conditional_detr_r50", "dab_detr_r50", "deformable_detr_r50",
]


def _loader(model_name: str) -> Callable[[], object]:
    import importlib

    return importlib.import_module(f"models.detr.{model_name}.load").load_model


def build_config_model(model_name: str, config: str, x):
    """Return (bench_model, precision, optimization, notes) for one config.

    Loads a FRESH model each time because +convbn folds weights in place.
    """
    import torch  # noqa: F401
    from optim.detr_acceleration.amp_fp16 import AutocastWrapper
    from optim.detr_acceleration.conv_bn_fold import fuse_conv_frozen_bn

    load = _loader(model_name)
    m = load()

    if config == "baseline":
        return m, "fp32", "none", "in-session baseline (same fixed image)"

    if config == "+convbn":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        err = getattr(m, "_convbn_equiv_max_err", None)
        return m, "fp32", "conv+frozenbn fold", (
            f"folded {n} pairs; equiv max_err={err:.1e}; exact -> mAP=baseline"
            if err is not None else f"folded {n} pairs; exact -> mAP=baseline"
        )

    if config == "+amp":
        return AutocastWrapper(m, dtype=torch.float16), "fp16-autocast", "amp autocast", (
            "weights fp32, conv/linear/matmul activations fp16, norms/softmax fp32"
        )

    if config == "+convbn+amp":
        fuse_conv_frozen_bn(m, sample_input=x, atol=1e-4, rtol=1e-3)
        n = getattr(m, "_convbn_folded_pairs", "?")
        return AutocastWrapper(m, dtype=torch.float16), "fp16-autocast", (
            "conv+frozenbn fold + amp autocast"
        ), f"folded {n} pairs, then autocast (stacked)"

    raise ValueError(f"unknown config: {config}")
```

- [ ] **Step 2: Rewire `run_matrix.py` to import from `op_configs`**

In `optim/detr_acceleration/run_matrix.py`:

1. Delete the `DEFAULT_MODELS = [...]` block (lines ~46-48).
2. Delete the `_loader` function (lines ~170-173).
3. Delete the entire `_build_config_model` function (lines ~189-225).
4. Add this import near the top (after the existing `from typing import ...` line):

```python
from optim.detr_acceleration.op_configs import DEFAULT_MODELS, build_config_model
```

5. In `run()`, change the one call site from `_build_config_model(model_name, config, x)` to `build_config_model(model_name, config, x)`.

- [ ] **Step 3: Verify the refactor is behavior-preserving**

Run: `python -m pytest optim/detr_acceleration/tests/test_run_matrix.py -v`
Expected: PASS (all 5 tests — the pure helpers `make_row`/`write_csv`/`build_summary` are untouched).

Run: `python -m py_compile optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py`
Expected: no output, exit 0 (both compile despite the lazy torch import).

- [ ] **Step 4: Commit**

```bash
git add optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py
git commit -m "refactor(optim): extract shared op_configs.build_config_model

Single source of truth for config->model mapping, shared by run_matrix and
the upcoming per-op delta harness. Behavior-preserving (test_run_matrix
unchanged).

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: `aggregate_optypes` — profiler records → per-op-type ms

**Files:**
- Create: `optim/detr_acceleration/profile_ops.py`
- Test: `optim/detr_acceleration/tests/test_profile_ops.py`

- [ ] **Step 1: Write the failing test**

Create `optim/detr_acceleration/tests/test_profile_ops.py`:

```python
"""Unit tests for profile_ops' pure (torch-free) helpers.

profile_ops imports torch lazily, so aggregate_optypes / diff_ops /
rank_leaderboard / write_op_csv need no GPU. The profiler path is Colab-verified.

    python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v
"""
import csv

from optim.detr_acceleration.profile_ops import (
    OP_COLUMNS,
    aggregate_optypes,
    diff_ops,
    rank_leaderboard,
    write_op_csv,
)


def test_aggregate_sums_per_optype_and_residual():
    records = [
        ("optype::Conv2d", 10.0),
        ("optype::Conv2d", 5.0),
        ("optype::ReLU", 2.0),
        ("some_aten_region", 99.0),  # not an optype:: tag -> ignored
    ]
    agg = aggregate_optypes(records, total_device_ms=20.0)
    assert agg["Conv2d"] == 15.0
    assert agg["ReLU"] == 2.0
    assert agg["fused/other"] == 3.0  # 20 - (15 + 2)


def test_aggregate_residual_floored_at_zero():
    agg = aggregate_optypes([("optype::Conv2d", 10.0)], total_device_ms=8.0)
    assert agg["fused/other"] == 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v`
Expected: FAIL with `ImportError` / `ModuleNotFoundError` (profile_ops does not exist yet).

- [ ] **Step 3: Write minimal implementation**

Create `optim/detr_acceleration/profile_ops.py`:

```python
"""Per-op-type acceleration-delta harness for the DETR family.

Runs the per-op-type profiler (torch.profiler, leaf modules tagged with
record_function("optype::ClassName")) under each optimization config and
reports the device-time delta PER OP-TYPE vs the fp32 baseline:

  - which ops a technique actually speeds up (Conv2d under +amp),
  - which it removes (FrozenBatchNorm2d under +convbn -> "folded"),
  - device time it can't attribute to a tagged op-type -> a single
    `fused/other` row (this is how torch.compile / CUDA graphs will surface
    once they land; for the eager convbn/amp configs the residual is small).

Artifacts (gitignored, results/optim/):
  - detr_acceleration_op_deltas.csv  (one row per model x config x op_type)
  - detr_acceleration_op_leaderboard.md  (op-types ranked by speedup)

Pure helpers (aggregate_optypes / diff_ops / rank_leaderboard / write_op_csv)
are torch-free and unit-tested locally. torch + torch.profiler are imported
lazily inside the profiler path, which is Colab-verified.

Usage on Colab (after utils/*.py Export cells):
    python -m optim.detr_acceleration.profile_ops
    python -m optim.detr_acceleration.profile_ops detr_r50 deformable_detr_r50
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, List, Tuple

OPTYPE_PREFIX = "optype::"
FUSED_LABEL = "fused/other"


def aggregate_optypes(
    records: List[Tuple[str, float]], total_device_ms: float
) -> Dict[str, float]:
    """Sum tagged leaf-region device times per op-type, plus a residual.

    `records` is [(label, inclusive_device_ms)] from the profiler. Only labels
    starting with "optype::" count; their class name is summed. The residual
    `fused/other` = total_device_ms - sum(tagged), floored at 0 (device time
    not under any tagged leaf region: top-level functional ops, or kernels a
    fusing backend merged away).
    """
    agg: Dict[str, float] = {}
    tagged = 0.0
    for label, ms in records:
        if not label.startswith(OPTYPE_PREFIX):
            continue
        op = label[len(OPTYPE_PREFIX):]
        agg[op] = agg.get(op, 0.0) + ms
        tagged += ms
    residual = total_device_ms - tagged
    agg[FUSED_LABEL] = residual if residual > 0 else 0.0
    return agg
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v`
Expected: PASS (both `test_aggregate_*` tests).

- [ ] **Step 5: Commit**

```bash
git add optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_profile_ops.py
git commit -m "feat(optim): aggregate_optypes - profiler records to per-op-type ms

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: `diff_ops` — baseline vs config → per-op delta rows

**Files:**
- Modify: `optim/detr_acceleration/profile_ops.py`
- Test: `optim/detr_acceleration/tests/test_profile_ops.py`

- [ ] **Step 1: Write the failing test**

Append to `optim/detr_acceleration/tests/test_profile_ops.py`:

```python
def test_diff_computes_speedup_and_delta():
    rows = diff_ops(
        "detr_r50", "+amp",
        {"Conv2d": 15.0, "ReLU": 2.0, "fused/other": 1.0},
        {"Conv2d": 9.0, "ReLU": 2.0, "fused/other": 1.0},
    )
    by = {r["op_type"]: r for r in rows}
    assert by["Conv2d"]["speedup"] == 1.667
    assert by["Conv2d"]["delta_ms"] == 6.0
    assert by["ReLU"]["speedup"] == 1.0
    assert set(rows[0]) == set(OP_COLUMNS)


def test_diff_marks_folded_op():
    rows = diff_ops(
        "detr_r50", "+convbn",
        {"FrozenBatchNorm2d": 13.0, "Conv2d": 30.0},
        {"Conv2d": 30.0},  # FrozenBN gone after the fold
    )
    by = {r["op_type"]: r for r in rows}
    assert by["FrozenBatchNorm2d"]["speedup"] == "folded"
    assert by["FrozenBatchNorm2d"]["config_ms"] == 0.0


def test_diff_flags_fused_row():
    rows = diff_ops("detr_r50", "+amp", {"fused/other": 1.0}, {"fused/other": 1.0})
    assert rows[0]["fused"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -k diff -v`
Expected: FAIL with `ImportError` (`diff_ops` not defined) or `cannot import name OP_COLUMNS`.

- [ ] **Step 3: Write minimal implementation**

Add to `optim/detr_acceleration/profile_ops.py` (after `aggregate_optypes`):

```python
OP_COLUMNS = [
    "model", "config", "op_type",
    "baseline_ms", "config_ms", "delta_ms", "speedup", "fused", "notes",
]


def diff_ops(
    model: str, config: str,
    baseline: Dict[str, float], config_agg: Dict[str, float],
) -> List[dict]:
    """Per-op-type delta rows for one config vs the baseline.

    speedup = baseline_ms / config_ms when both > 0; "folded" when the op
    existed at baseline but is gone under the config (config_ms == 0); ""
    otherwise. fused is True for the `fused/other` row.
    """
    op_types: List[str] = list(baseline.keys())
    for op in config_agg:
        if op not in baseline:
            op_types.append(op)

    rows: List[dict] = []
    for op in op_types:
        b = baseline.get(op, 0.0)
        c = config_agg.get(op, 0.0)
        if b > 0 and c > 0:
            speedup: object = round(b / c, 3)
        elif b > 0 and c == 0:
            speedup = "folded"
        else:
            speedup = ""
        rows.append({
            "model": model,
            "config": config,
            "op_type": op,
            "baseline_ms": round(b, 4),
            "config_ms": round(c, 4),
            "delta_ms": round(b - c, 4),
            "speedup": speedup,
            "fused": op == FUSED_LABEL,
            "notes": "",
        })
    return rows
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -k diff -v`
Expected: PASS (3 diff tests).

- [ ] **Step 5: Commit**

```bash
git add optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_profile_ops.py
git commit -m "feat(optim): diff_ops - per-op-type delta rows (speedup/folded/fused)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: `rank_leaderboard` — rows → ranked markdown

**Files:**
- Modify: `optim/detr_acceleration/profile_ops.py`
- Test: `optim/detr_acceleration/tests/test_profile_ops.py`

- [ ] **Step 1: Write the failing test**

Append to `optim/detr_acceleration/tests/test_profile_ops.py`:

```python
def _row(model, config, op, speedup, delta):
    return {
        "model": model, "config": config, "op_type": op,
        "baseline_ms": 0.0, "config_ms": 0.0, "delta_ms": delta,
        "speedup": speedup, "fused": op == "fused/other", "notes": "",
    }


def test_leaderboard_ranks_by_speedup_desc_within_config():
    rows = [
        _row("detr_r50", "+amp", "ReLU", 1.111, 0.2),
        _row("detr_r50", "+amp", "Conv2d", 1.667, 6.0),
    ]
    md = rank_leaderboard(rows)
    assert "## +amp" in md
    assert md.index("Conv2d") < md.index("ReLU")  # higher speedup ranked first


def test_leaderboard_handles_folded_and_groups_configs():
    rows = [
        _row("detr_r50", "+amp", "Conv2d", 1.667, 6.0),
        _row("detr_r50", "+convbn", "FrozenBatchNorm2d", "folded", 13.0),
    ]
    md = rank_leaderboard(rows)
    assert "## +amp" in md
    assert "## +convbn" in md
    assert "folded" in md
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -k leaderboard -v`
Expected: FAIL with `ImportError` (`rank_leaderboard` not defined).

- [ ] **Step 3: Write minimal implementation**

Add to `optim/detr_acceleration/profile_ops.py`:

```python
def rank_leaderboard(rows: List[dict]) -> str:
    """Markdown: per config, op-types ranked by speedup (numeric first, desc).

    The combine-with-friends synthesis - names the biggest per-op win of each
    technique and the ops it removed outright.
    """
    configs: List[str] = []
    for r in rows:
        if r["config"] not in configs:
            configs.append(r["config"])

    out: List[str] = [
        "# DETR Acceleration - Per-Op Speedup Leaderboard",
        "",
        "Per-op-type device-time deltas (torch.profiler self_device_time, "
        "baseline vs config). speedup = baseline_ms / config_ms; `folded` = op "
        "removed by the technique; `fused/other` = device time the profiler could "
        "not attribute to a tagged op-type (top-level functional ops, or kernels a "
        "fusing backend merged away).",
        "",
    ]

    def _key(r: dict) -> float:
        s = r["speedup"]
        return s if isinstance(s, (int, float)) else -1.0

    for config in configs:
        out.append(f"## {config}")
        crows = sorted(
            (r for r in rows if r["config"] == config), key=_key, reverse=True
        )
        for r in crows:
            s = r["speedup"]
            sp_txt = f"{s:.3f}x" if isinstance(s, (int, float)) else (s or "n/a")
            out.append(
                f"- {r['model']} / {r['op_type']}: {sp_txt} "
                f"(saved {r['delta_ms']:.2f} ms)"
            )
        out.append("")

    return "\n".join(out)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -k leaderboard -v`
Expected: PASS (2 leaderboard tests).

- [ ] **Step 5: Commit**

```bash
git add optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_profile_ops.py
git commit -m "feat(optim): rank_leaderboard - per-op speedup ranking markdown

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 5: `write_op_csv` — rows → CSV with fixed column order

**Files:**
- Modify: `optim/detr_acceleration/profile_ops.py`
- Test: `optim/detr_acceleration/tests/test_profile_ops.py`

- [ ] **Step 1: Write the failing test**

Append to `optim/detr_acceleration/tests/test_profile_ops.py`:

```python
def test_write_op_csv_roundtrip(tmp_path):
    rows = diff_ops(
        "detr_r50", "+amp",
        {"Conv2d": 15.0, "fused/other": 1.0},
        {"Conv2d": 9.0, "fused/other": 1.0},
    )
    p = tmp_path / "op_deltas.csv"
    write_op_csv(rows, p)
    with p.open(encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert list(got[0].keys()) == OP_COLUMNS
    assert got[0]["model"] == "detr_r50"
    assert got[0]["op_type"] == "Conv2d"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -k write_op_csv -v`
Expected: FAIL with `ImportError` (`write_op_csv` not defined).

- [ ] **Step 3: Write minimal implementation**

Add to `optim/detr_acceleration/profile_ops.py`:

```python
def write_op_csv(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OP_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in OP_COLUMNS})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v`
Expected: PASS (all tests — aggregate, diff, leaderboard, write).

- [ ] **Step 5: Commit**

```bash
git add optim/detr_acceleration/profile_ops.py optim/detr_acceleration/tests/test_profile_ops.py
git commit -m "feat(optim): write_op_csv - fixed-column op-delta CSV writer

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 6: Profiler path + orchestration (`profile_optypes`, `run`, `main`)

**Files:**
- Modify: `optim/detr_acceleration/profile_ops.py`

Torch-dependent — local bar is `py_compile`; correctness is Colab-verified. No new local unit test (torch unavailable locally).

- [ ] **Step 1: Add the profiler path and orchestration**

Add to `optim/detr_acceleration/profile_ops.py` (after the pure helpers). The `_device_ms` helper carries the PyTorch ≥2.4 `self_cuda_time_total → self_device_time_total` rename shim (CLAUDE.md) and an inclusive/self switch:

```python
RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "optim"
PROFILED_CONFIGS = ["+convbn", "+amp", "+convbn+amp"]
PROFILE_WARMUP = 10
PROFILE_ITERS = 30


def _device_ms(evt, *, self_time: bool) -> float:
    """Device (CUDA) time in ms from a profiler event averageObject.

    PyTorch >=2.4 renamed self_cuda_time_total -> self_device_time_total (and
    cuda_time_total -> device_time_total) with no back-compat alias. Try the
    new name first, fall back to the old. Values are microseconds.
    """
    names = (("self_device_time_total", "self_cuda_time_total") if self_time
             else ("device_time_total", "cuda_time_total"))
    for attr in names:
        v = getattr(evt, attr, None)
        if v is not None:
            return float(v) / 1000.0
    return 0.0


def _tag_leaves(model) -> list:
    """Bracket every leaf module's forward in a record_function("optype::Cls").

    Leaf modules don't nest, so their regions don't overlap and their inclusive
    device time partitions cleanly by op-type. Returns hook handles to remove.
    """
    import torch

    handles = []
    for _name, module in model.named_modules():
        if len(list(module.children())) > 0:
            continue  # leaf modules only
        cls = type(module).__name__
        ctx: dict = {}

        def _pre(_mod, _inp, _cls=cls, _ctx=ctx):
            rf = torch.profiler.record_function(f"{OPTYPE_PREFIX}{_cls}")
            rf.__enter__()
            _ctx["rf"] = rf

        def _post(_mod, _inp, _out, _ctx=ctx):
            rf = _ctx.pop("rf", None)
            if rf is not None:
                rf.__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(_pre))
        handles.append(module.register_forward_hook(_post))
    return handles


def profile_optypes(model, x) -> Tuple[List[Tuple[str, float]], float]:
    """Profile `model(x)` and return ([(optype-label, inclusive_ms)], total_ms).

    Per-inference (divides by PROFILE_ITERS). Tags the *inner* model when given
    an AutocastWrapper (its .model attribute) so the leaf hooks fire on the real
    modules, not the wrapper. total_ms is the sum of self device time over all
    events (the kernel total); inclusive per-region times feed aggregate_optypes.
    """
    import torch
    from torch.profiler import ProfilerActivity, profile

    inner = getattr(model, "model", model)  # unwrap AutocastWrapper
    handles = _tag_leaves(inner)
    try:
        with torch.inference_mode():
            for _ in range(PROFILE_WARMUP):
                model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(PROFILE_ITERS):
                    model(x)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    evts = prof.key_averages()
    records = [
        (e.key, _device_ms(e, self_time=False) / PROFILE_ITERS)
        for e in evts if e.key.startswith(OPTYPE_PREFIX)
    ]
    total = sum(_device_ms(e, self_time=True) for e in evts) / PROFILE_ITERS
    return records, total


def _get_input():
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from utils.coco_loader import get_fixed_image

        return get_fixed_image().to(dev), "utils.coco_loader.get_fixed_image"
    except Exception as e:  # noqa: BLE001
        print(f"[input] get_fixed_image unavailable ({e!r}); random 1x3x640x640")
        return torch.randn(1, 3, 640, 640, device=dev), "random 1x3x640x640"


def run(models: List[str]) -> List[dict]:
    from optim.detr_acceleration.op_configs import build_config_model

    x, src = _get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    rows: List[dict] = []
    for model_name in models:
        print(f"\n===== {model_name} =====")
        try:
            base_model = build_config_model(model_name, "baseline", x)[0]
            base_records, base_total = profile_optypes(base_model, x)
            base_agg = aggregate_optypes(base_records, base_total)
            print(f"  baseline ops: " + ", ".join(
                f"{k}={v:.2f}ms" for k, v in sorted(
                    base_agg.items(), key=lambda kv: -kv[1])[:5]))
        except Exception as e:  # noqa: BLE001 - no baseline -> skip this model
            import traceback
            traceback.print_exc()
            rows.append({
                "model": model_name, "config": "baseline", "op_type": FUSED_LABEL,
                "baseline_ms": "", "config_ms": "", "delta_ms": "", "speedup": "",
                "fused": True, "notes": f"FAILED baseline: {type(e).__name__}: {e}",
            })
            continue

        for config in PROFILED_CONFIGS:
            try:
                cfg_model = build_config_model(model_name, config, x)[0]
                cfg_records, cfg_total = profile_optypes(cfg_model, x)
                cfg_agg = aggregate_optypes(cfg_records, cfg_total)
                rows.extend(diff_ops(model_name, config, base_agg, cfg_agg))
                print(f"  {config:14s} ok ({len(cfg_agg)} op-types)")
            except Exception as e:  # noqa: BLE001 - record failure, continue
                import traceback
                traceback.print_exc()
                rows.append({
                    "model": model_name, "config": config, "op_type": FUSED_LABEL,
                    "baseline_ms": "", "config_ms": "", "delta_ms": "", "speedup": "",
                    "fused": True, "notes": f"FAILED: {type(e).__name__}: {e}",
                })
                print(f"  {config:14s} FAILED: {type(e).__name__}")
    return rows


def main(argv: List[str]) -> int:
    import torch

    if not torch.cuda.is_available():
        print("WARNING: no CUDA - device times are 0 / not comparable to Part 1.")
    from optim.detr_acceleration.op_configs import DEFAULT_MODELS

    models = argv[1:] or DEFAULT_MODELS
    rows = run(models)

    csv_path = RESULTS_DIR / "detr_acceleration_op_deltas.csv"
    md_path = RESULTS_DIR / "detr_acceleration_op_leaderboard.md"
    write_op_csv(rows, csv_path)
    md_path.write_text(rank_leaderboard(rows), encoding="utf-8")
    print(f"\nwrote {csv_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 2: Verify it compiles and the full local suite still passes**

Run: `python -m py_compile optim/detr_acceleration/profile_ops.py`
Expected: no output, exit 0.

Run: `python -m pytest optim/detr_acceleration/tests/ -v`
Expected: PASS (test_profile_ops.py + test_run_matrix.py + test_conv_bn_fold.py + test_amp_fp16.py — the torch-free ones run; any torch-requiring tests skip/behave as they already do locally).

- [ ] **Step 3: Commit**

```bash
git add optim/detr_acceleration/profile_ops.py
git commit -m "feat(optim): profile_ops profiler path + orchestration

Tags leaf modules with record_function optype regions, profiles each config,
diffs per op-type vs baseline, writes op_deltas.csv + leaderboard MD. Torch
imported lazily; Colab-verified. Includes the >=2.4 self_device_time shim.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 7: Colab verification note (manual, no code)

**Files:** none (manual run on Colab T4, recorded in the PR/notebook).

This task is the GPU correctness gate the local tests can't cover. Run after pushing, on Colab, with `utils/*.py` Export cells already run.

- [ ] **Step 1: Run the harness on one backbone-bound model**

Run on Colab: `!python -m optim.detr_acceleration.profile_ops detr_r50`
Expected:
- `Conv2d`, `FrozenBatchNorm2d`, `ReLU`, `Linear` appear as op-type rows.
- Under `+convbn`, `FrozenBatchNorm2d` shows `speedup == folded` (removed).
- Under `+amp`, `Conv2d` and `Linear` show speedup > 1.0.
- The `fused/other` residual for the eager configs is a *small* fraction of total device time (sanity check that leaf tagging covered most kernels and the AutocastWrapper was unwrapped).

- [ ] **Step 2: Run the full default set**

Run on Colab: `!python -m optim.detr_acceleration.profile_ops`
Expected: `results/optim/detr_acceleration_op_deltas.csv` and `detr_acceleration_op_leaderboard.md` written, covering all four models; Deformable's MSDA-bound profile shows a larger `fused/other` (its custom attention isn't a standard leaf op-type) — note it, it's expected and motivates technique #3.

- [ ] **Step 3: Sanity-cross-check against Part 1**

Confirm the baseline op-type ordering (Conv2d > FrozenBatchNorm2d > ReLU on detr_r50) matches `outputs/antoine/detr_r50/results/backbone_ops.csv` within profiler noise. If `fused/other` dominates an *eager* config, the leaf tagging or autocast unwrap regressed — investigate before trusting the deltas.

---

## Self-review notes

- **Spec coverage:** shared builder (Task 1), op-type aggregation incl. `fused/other` (Task 2), per-op delta incl. folded/fused flags (Task 3), ranked leaderboard (Task 4), CSV (Task 5), profiler path + autocast unwrap + ≥2.4 shim + orchestration (Task 6), Colab GPU gate (Task 7). All spec sections map to a task.
- **Type consistency:** `OP_COLUMNS`, `FUSED_LABEL`, `OPTYPE_PREFIX` defined once and reused; `aggregate_optypes` returns `Dict[str,float]` consumed by `diff_ops`; `diff_ops` rows carry exactly `OP_COLUMNS` keys, consumed by `rank_leaderboard` and `write_op_csv`. `profile_optypes` returns `(records, total)` matching `aggregate_optypes`'s signature.
- **No placeholders:** every code step is complete and runnable.
