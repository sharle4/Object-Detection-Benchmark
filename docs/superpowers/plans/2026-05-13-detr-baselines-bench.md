# DETR-Family Baseline Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a benchmark script per DETR-family model (5 total) plus a top-level aggregator that produces `results/distill/baseline_detr_family.csv` on Colab T4.

**Architecture:** Each per-model `bench.py` is a 10-line wrapper that calls a shared `models/detr/_bench_common.run_bench(model_name, load_model)` helper. The helper runs `utils.loop_bench.benchmark_inference` on a fixed image, then `utils.coco_eval.evaluate_map`, then writes `results/distill/<model>.json` and appends to `results/distill/baseline_log.txt`. `run_all_baselines.py` runs all five sequentially and aggregates the JSONs into the CSV. DN-DETR's `load.py` is amended so `load_model()` returns an HF-shaped wrapper, so all five models share one code path.

**Tech Stack:** Python 3.10+, torch + transformers (from `models/detr/requirements-detr.txt`), pycocotools (from `utils/notebooks/00_setup_colab.ipynb`). Runtime target: Colab T4 GPU.

**Spec:** [docs/superpowers/specs/2026-05-13-detr-baselines-bench-design.md](../specs/2026-05-13-detr-baselines-bench-design.md)

## Local testing bar

Per CLAUDE.md, the local Python env (3.14.3) has no torch/transformers/pycocotools. Local verification per task is `python -m py_compile <path>` (syntax + AST), since modules that import torch cannot be imported locally. Runtime smoke tests run on Colab in a follow-up session and are out of scope for this plan.

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `models/detr/dn_detr_r50/load.py` | MODIFY | Add `_DnDetrHFShim` wrapper so `load_model()` returns an HF-shaped module |
| `models/detr/_bench_common.py` | CREATE | Shared `run_bench(model_name, load_model)` helper: latency + mAP + JSON + log |
| `models/detr/detr_r50/bench.py` | CREATE | Per-model entrypoint, 10 lines |
| `models/detr/deformable_detr_r50/bench.py` | CREATE | Per-model entrypoint, 10 lines |
| `models/detr/conditional_detr_r50/bench.py` | CREATE | Per-model entrypoint, 10 lines |
| `models/detr/dab_detr_r50/bench.py` | CREATE | Per-model entrypoint, 10 lines |
| `models/detr/dn_detr_r50/bench.py` | CREATE | Per-model entrypoint, 10 lines |
| `models/detr/run_all_baselines.py` | CREATE | Run all 5 + aggregate JSONs → CSV |
| `.gitignore` | MODIFY | Ignore `results/distill/` output artifacts |

---

### Task 1: Modify DN-DETR loader to return an HF-shaped wrapper

**Files:**
- Modify: `models/detr/dn_detr_r50/load.py`

- [ ] **Step 1: Replace the file with the wrapped version**

Overwrite `models/detr/dn_detr_r50/load.py` with:

```python
"""Loader for DN-DETR R50 from vendored IDEA-Research/DN-DETR + Google Drive checkpoint.

load_model() returns an HF-shaped wrapper: it accepts a pixel_values tensor and
returns SimpleNamespace(logits, pred_boxes), matching the HF DETR-family models.
This lets utils.loop_bench and utils.coco_eval.detr_adapter consume DN-DETR
without any branching.
"""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

VENDOR = Path(__file__).parent / "vendor"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "checkpoint.pth"
sys.path.insert(0, str(VENDOR))

from models.DN_DAB_DETR import build_DABDETR  # noqa: E402
from util.misc import NestedTensor  # noqa: E402


def _args() -> SimpleNamespace:
    """Args namespace for build_DABDETR; mirrors vendor/main.py parser defaults."""
    return SimpleNamespace(
        dataset_file="coco", device="cuda" if torch.cuda.is_available() else "cpu",
        backbone="resnet50", dilation=False, position_embedding="sine",
        pe_temperatureH=20, pe_temperatureW=20, batch_norm_type="FrozenBatchNorm2d",
        return_interm_layers=False, backbone_freeze_keywords=None, lr_backbone=1e-5,
        hidden_dim=256, dropout=0.0, nheads=8, dim_feedforward=2048,
        enc_layers=6, dec_layers=6, num_queries=300, num_patterns=0,
        transformer_activation="prelu", pre_norm=False, random_refpoints_xy=False,
        aux_loss=True, masks=False, frozen_weights=None, num_select=300,
        focal_alpha=0.25, eos_coef=0.1,
        cls_loss_coef=1, bbox_loss_coef=5, giou_loss_coef=2,
        mask_loss_coef=1, dice_loss_coef=1,
        set_cost_class=2, set_cost_bbox=5, set_cost_giou=2,
        use_dn=False, scalar=5, label_noise_scale=0.2, box_noise_scale=0.4,
        contrastive=False, use_mqs=False, use_lft=False,
    )


class _DnDetrHFShim(nn.Module):
    """Wraps the vendor DN-DETR so callers can pass a pixel_values tensor and get
    SimpleNamespace(logits, pred_boxes), matching the HF DETR-family contract."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, pixel_values: torch.Tensor):
        b, _, h, w = pixel_values.shape
        mask = torch.zeros(b, h, w, dtype=torch.bool, device=pixel_values.device)
        samples = NestedTensor(pixel_values, mask)
        out = self.inner(samples)
        return SimpleNamespace(logits=out["pred_logits"], pred_boxes=out["pred_boxes"])


def load_model() -> torch.nn.Module:
    """Returns DN-DETR R50 wrapped to match the HF DETR-family call/return
    contract, in eval mode, on CUDA if available."""
    inner, _, _ = build_DABDETR(_args())
    state = torch.load(CHECKPOINT, map_location="cpu")
    inner.load_state_dict(state["model"], strict=False)
    inner.eval()
    model = _DnDetrHFShim(inner)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: DN-DETR R50 (vendored, HF-shim wrapped)")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
```

- [ ] **Step 2: Syntax check**

Run: `python -m py_compile models/detr/dn_detr_r50/load.py`
Expected: exit code 0, no output.

- [ ] **Step 3: Commit**

```bash
git add models/detr/dn_detr_r50/load.py
git commit -m "feat(dn-detr): wrap loader to return HF-shaped module

Wrap the vendor DN-DETR model in _DnDetrHFShim so load_model() accepts
pixel_values tensors and returns SimpleNamespace(logits, pred_boxes),
matching the HF DETR-family contract. Lets the shared bench harness
and coco_eval.detr_adapter consume DN-DETR with no branching."
```

---

### Task 2: Create `_bench_common.py` shared helper

**Files:**
- Create: `models/detr/_bench_common.py`

- [ ] **Step 1: Write the helper module**

Create `models/detr/_bench_common.py`:

```python
"""Shared benchmark runner for DETR-family baselines.

Implements the mandatory protocol:
  - Latency on a single fixed image (n_warmup=50, n_iters=1000) via
    utils.loop_bench.benchmark_inference (torch.cuda.Event + synchronize,
    torch.inference_mode).
  - mAP@[0.5:0.95] on the team-shared 2000-image COCO val2017 subset via
    utils.coco_eval.evaluate_map(detr_adapter).
  - Writes results/distill/<model>.json and appends to
    results/distill/baseline_log.txt.

All five DETR-family models share this code path: HF DETR / Deformable DETR /
Conditional DETR / DAB-DETR use it directly; DN-DETR uses it after the
_DnDetrHFShim wrapper applied in its load.py.
"""
from __future__ import annotations
import gc
import json
import random
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from utils.loop_bench import benchmark_inference
from utils.coco_loader import get_coco_val_subset, get_fixed_image
from utils.coco_eval import evaluate_map, detr_adapter

N_WARMUP = 50
N_ITERS = 1000
N_IMAGES = 2000
SEED = 42

RESULTS_DIR = Path("results/distill")
LOG_FILE = RESULTS_DIR / "baseline_log.txt"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")
    print(msg)


def run_bench(model_name: str, load_model: Callable[[], torch.nn.Module]) -> Optional[dict]:
    """Run latency + mAP for one model. Returns the result dict, or None on failure.

    On failure, the traceback is appended to baseline_log.txt and no JSON is written
    (so a stale JSON cannot mask a failed run).
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _now_iso()
    _log(f"=== {ts}  model={model_name} ===")
    _seed_all(SEED)

    model = None
    try:
        model = load_model()
        params_M = sum(p.numel() for p in model.parameters()) / 1e6
        _log(f"params: {params_M:.1f}M")

        fixed = get_fixed_image()
        lat = benchmark_inference(model, fixed, n_warmup=N_WARMUP, n_iters=N_ITERS)
        _log(
            f"latency: mean={lat['mean_ms']:.2f}ms std={lat['std_ms']:.2f}ms "
            f"p50={lat['p50']:.2f}ms p95={lat['p95']:.2f}ms p99={lat['p99']:.2f}ms "
            f"fps={lat['fps']:.2f} (n_iters={lat['n_iters']}, device={lat['device']})"
        )

        ds = get_coco_val_subset(n_images=N_IMAGES)
        m = evaluate_map(model, ds, output_adapter=detr_adapter)
        _log(
            f"mAP: {m['mAP']:.3f}  mAP_50: {m['mAP_50']:.3f}  mAP_75: {m['mAP_75']:.3f}  "
            f"n_predictions: {m['n_predictions']}"
        )

        result = {
            "model": model_name,
            "params_M": float(params_M),
            "mAP": m["mAP"],
            "mAP_50": m["mAP_50"],
            "mAP_75": m["mAP_75"],
            "mAP_small": m["mAP_small"],
            "mAP_medium": m["mAP_medium"],
            "mAP_large": m["mAP_large"],
            "n_predictions": m["n_predictions"],
            "latency_mean_ms": lat["mean_ms"],
            "latency_std_ms": lat["std_ms"],
            "latency_p50_ms": lat["p50"],
            "latency_p95_ms": lat["p95"],
            "latency_p99_ms": lat["p99"],
            "fps": lat["fps"],
            "n_iters": lat["n_iters"],
            "device": lat["device"],
            "timestamp": ts,
        }

        out_path = RESULTS_DIR / f"{model_name}.json"
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        _log(f"wrote {out_path}")
        return result

    except Exception:
        _log(f"FAILED model={model_name}")
        _log(traceback.format_exc())
        return None

    finally:
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
```

- [ ] **Step 2: Syntax check**

Run: `python -m py_compile models/detr/_bench_common.py`
Expected: exit code 0, no output.

- [ ] **Step 3: Commit**

```bash
git add models/detr/_bench_common.py
git commit -m "feat(detr): add shared benchmark helper

models/detr/_bench_common.run_bench(name, load_model) runs the mandatory
single-image latency + COCO mAP protocol and writes results/distill/<name>.json
plus an appended log. Failures are caught, logged, and return None so one bad
model doesn't block the others."
```

---

### Task 3: Create per-model `bench.py` entrypoints (all 5)

**Files:**
- Create: `models/detr/detr_r50/bench.py`
- Create: `models/detr/deformable_detr_r50/bench.py`
- Create: `models/detr/conditional_detr_r50/bench.py`
- Create: `models/detr/dab_detr_r50/bench.py`
- Create: `models/detr/dn_detr_r50/bench.py`

Each file is intentionally identical apart from the imports and `MODEL_NAME`. Five small commits would be noise; this task does all five as one commit.

- [ ] **Step 1: Create `detr_r50/bench.py`**

Write `models/detr/detr_r50/bench.py`:

```python
"""Baseline benchmark for DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.detr_r50.load import load_model

MODEL_NAME = "detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

- [ ] **Step 2: Create `deformable_detr_r50/bench.py`**

Write `models/detr/deformable_detr_r50/bench.py`:

```python
"""Baseline benchmark for Deformable DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.deformable_detr_r50.load import load_model

MODEL_NAME = "deformable_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

- [ ] **Step 3: Create `conditional_detr_r50/bench.py`**

Write `models/detr/conditional_detr_r50/bench.py`:

```python
"""Baseline benchmark for Conditional DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.conditional_detr_r50.load import load_model

MODEL_NAME = "conditional_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

- [ ] **Step 4: Create `dab_detr_r50/bench.py`**

Write `models/detr/dab_detr_r50/bench.py`:

```python
"""Baseline benchmark for DAB-DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.dab_detr_r50.load import load_model

MODEL_NAME = "dab_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

- [ ] **Step 5: Create `dn_detr_r50/bench.py`**

Write `models/detr/dn_detr_r50/bench.py`:

```python
"""Baseline benchmark for DN-DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench.

DN-DETR's load_model() returns an HF-shaped wrapper (see dn_detr_r50/load.py::_DnDetrHFShim),
so it shares the exact code path of the four HF DETR models.
"""
from models.detr._bench_common import run_bench
from models.detr.dn_detr_r50.load import load_model

MODEL_NAME = "dn_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

- [ ] **Step 6: Syntax-check all five**

Run:
```bash
python -m py_compile models/detr/detr_r50/bench.py models/detr/deformable_detr_r50/bench.py models/detr/conditional_detr_r50/bench.py models/detr/dab_detr_r50/bench.py models/detr/dn_detr_r50/bench.py
```
Expected: exit code 0, no output.

- [ ] **Step 7: Commit**

```bash
git add models/detr/detr_r50/bench.py models/detr/deformable_detr_r50/bench.py models/detr/conditional_detr_r50/bench.py models/detr/dab_detr_r50/bench.py models/detr/dn_detr_r50/bench.py
git commit -m "feat(detr): add per-model bench entrypoints

Five thin wrappers that call _bench_common.run_bench(MODEL_NAME, load_model).
Each is callable as 'python -m models.detr.<model>.bench' on Colab."
```

---

### Task 4: Create `run_all_baselines.py` aggregator

**Files:**
- Create: `models/detr/run_all_baselines.py`

- [ ] **Step 1: Write the aggregator**

Write `models/detr/run_all_baselines.py`:

```python
"""Run all 5 DETR-family baselines sequentially and aggregate JSONs to a CSV.

Each model is run via _bench_common.run_bench, which writes results/distill/<name>.json
on success and logs the traceback on failure (continuing with the next model).
After all five attempts, this script reads every JSON that exists and writes
results/distill/baseline_detr_family.csv with the required columns.

The (model_name, load_model) list below is the canonical row order in the CSV.
"""
from __future__ import annotations
import csv
import gc
import json

import torch

from models.detr._bench_common import RESULTS_DIR, _log, _now_iso, run_bench
from models.detr.detr_r50.load import load_model as load_detr_r50
from models.detr.deformable_detr_r50.load import load_model as load_deformable_detr_r50
from models.detr.conditional_detr_r50.load import load_model as load_conditional_detr_r50
from models.detr.dab_detr_r50.load import load_model as load_dab_detr_r50
from models.detr.dn_detr_r50.load import load_model as load_dn_detr_r50

MODELS = [
    ("detr_r50",             load_detr_r50),
    ("deformable_detr_r50",  load_deformable_detr_r50),
    ("conditional_detr_r50", load_conditional_detr_r50),
    ("dab_detr_r50",         load_dab_detr_r50),
    ("dn_detr_r50",          load_dn_detr_r50),
]

CSV_PATH = RESULTS_DIR / "baseline_detr_family.csv"
CSV_COLUMNS = ["model", "params_M", "mAP", "latency_mean_ms", "latency_std_ms", "latency_p95_ms", "fps"]


def main() -> None:
    succeeded: list[str] = []
    failed: list[str] = []
    for name, loader in MODELS:
        result = run_bench(name, loader)
        if result is None:
            failed.append(name)
        else:
            succeeded.append(name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = []
    for name, _ in MODELS:
        json_path = RESULTS_DIR / f"{name}.json"
        if not json_path.exists():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        rows.append({k: data[k] for k in CSV_COLUMNS})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    _log(f"=== {_now_iso()}  run_all_baselines summary ===")
    _log(f"succeeded ({len(succeeded)}): {', '.join(succeeded) or '(none)'}")
    _log(f"failed    ({len(failed)}): {', '.join(failed) or '(none)'}")
    _log(f"wrote {CSV_PATH} ({len(rows)} row(s))")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Syntax check**

Run: `python -m py_compile models/detr/run_all_baselines.py`
Expected: exit code 0, no output.

- [ ] **Step 3: Commit**

```bash
git add models/detr/run_all_baselines.py
git commit -m "feat(detr): add run_all_baselines aggregator

Runs all 5 DETR-family benches sequentially. Continues past per-model
failures, reads the surviving per-model JSONs, and writes
results/distill/baseline_detr_family.csv with the 7-column schema
(model, params_M, mAP, latency_{mean,std,p95}_ms, fps)."
```

---

### Task 5: Gitignore `results/distill/` output artifacts

**Files:**
- Modify: `.gitignore`

- [ ] **Step 1: Append the ignore rules**

Append to `.gitignore` (after the existing content):

```
results/distill/*.json
results/distill/*.csv
results/distill/baseline_log.txt
```

This keeps re-run output from polluting `git status`. The CSV can still be committed explicitly with `git add -f` when capturing a milestone snapshot.

- [ ] **Step 2: Verify the rules match**

Run from a shell:
```bash
mkdir -p results/distill && touch results/distill/x.json results/distill/x.csv results/distill/baseline_log.txt && git status --short && rm -rf results/distill
```
Expected: `git status --short` shows none of the three touched files as untracked (`??`). After verification, the `rm -rf` removes the test directory.

- [ ] **Step 3: Commit**

```bash
git add .gitignore
git commit -m "chore: gitignore results/distill output artifacts

JSON / CSV / log files written by the DETR baseline benches regenerate
on every run; keep them out of git status. Use 'git add -f' to commit
a milestone CSV snapshot deliberately."
```

---

## Self-review

**Spec coverage:**
- DN-DETR wrapper change → Task 1 ✓
- `_bench_common.run_bench` (latency + mAP + JSON + log + memory free) → Task 2 ✓
- Per-model bench.py × 5, callable as `python -m models.detr.<model>.bench` → Task 3 ✓
- `run_all_baselines.py` (sequential, error-tolerant, CSV aggregation, summary log) → Task 4 ✓
- `.gitignore` for outputs → Task 5 ✓
- CSV schema (`model, params_M, mAP, latency_mean_ms, latency_std_ms, latency_p95_ms, fps`) → Task 4 CSV_COLUMNS ✓
- Fixed image cross-model — uses `get_fixed_image()` in Task 2 ✓
- Seeding (`seed=42`) — `_seed_all(SEED)` in Task 2 ✓
- Hard-coded protocol numbers (50 / 1000 / 2000) — module-level constants in Task 2 ✓
- No-flag CLI — Tasks 3 and 4 ✓
- Per-model JSON, not append-only CSV — Task 2 writes JSON, Task 4 aggregates ✓
- Error tolerance (one fail doesn't block others) — Task 2 try/except + Task 4 continue ✓

**Placeholder scan:** no TBD/TODO/"fill in"/"similar to" wording. All code blocks complete.

**Type consistency:**
- `run_bench` signature: `(model_name: str, load_model: Callable[[], torch.nn.Module]) -> Optional[dict]` — matches both call sites (per-model `bench.py` and `run_all_baselines.py`).
- `MODELS` list of `(name, loader)` tuples in Task 4 — names match the directory names referenced in Task 3 (`detr_r50`, `deformable_detr_r50`, `conditional_detr_r50`, `dab_detr_r50`, `dn_detr_r50`).
- `RESULTS_DIR`, `_log`, `_now_iso` re-imported in Task 4 from `_bench_common` — all three exist in Task 2.
- `CSV_COLUMNS` keys (`params_M`, `mAP`, `latency_mean_ms`, `latency_std_ms`, `latency_p95_ms`, `fps`) all appear as keys in the result dict written in Task 2.

Plan ready.
