# Utils Notebooks (Colab) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver four Colab notebooks under `utils/notebooks/` that build and export the team's shared benchmarking utilities (`benchmark_inference`, `get_coco_val_subset`, `evaluate_map`), plus a README explaining the workflow.

**Architecture:** Four standalone Jupyter v4 notebooks. Each implementation notebook (01/02/03) uses `%%writefile` on its core cell to write canonical `.py` to `utils/`. `00_setup_colab` mounts Drive, installs deps, clones repo, sets `PROJECT_ROOT`. README is a workflow guide. Notebooks are the source of truth; `.py` files are generated artifacts.

**Tech Stack:** Python 3.11, torch 2.4.1, torchvision 0.19.1, pycocotools 2.0.8, Jupyter notebook JSON format (v4, minor 5).

---

## Notebook JSON template

All four notebooks share this top-level skeleton. The `cells` array is the per-task variable.

```json
{
 "cells": [ ... ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.11.0"},
  "colab": {"provenance": []}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

Cell shapes:
```json
{"cell_type": "markdown", "metadata": {}, "source": ["line1\n", "line2"]}
{"cell_type": "code",     "metadata": {}, "execution_count": null, "outputs": [], "source": ["import x\n", "x = 1"]}
```

`source` is a list of strings; each entry typically ends with `\n` except the last.

---

## Task 0: Scaffold utils package

**Files:**
- Create: `utils/__init__.py` (empty)

- [ ] **Step 1: Create empty `utils/__init__.py`**

Content: empty file (zero bytes).

- [ ] **Step 2: Commit**

```bash
git add utils/__init__.py
git commit -m "chore(utils): scaffold utils package"
```

---

## Task 1: 00_setup_colab.ipynb

**Files:**
- Create: `utils/notebooks/00_setup_colab.ipynb`

Construct a Jupyter v4 notebook with the following 13 cells in order.

**Cell 1 (markdown):**

```
# 00 — Colab Bootstrap

Run this once per Colab session.

After this notebook completes, you'll have:
- Google Drive mounted
- GPU verified (T4)
- Pinned deps installed
- Repo cloned to `/content/project-dsai`
- `PROJECT_ROOT` set so other notebooks can `sys.path` to it
```

**Cell 2 (code):**

```python
GITLAB_REPO_URL = ""  # set this, e.g. "https://gitlab.com/your-org/project-dsai.git"
BRANCH = "main"
DRIVE_FOLDER = "dsai_coco"
```

**Cell 3 (markdown):**

```
## Drive mount

We cache COCO (~1.3 GB images + 250 MB annotations) on Drive so re-downloads don't happen every Colab session.
```

**Cell 4 (code):**

```python
from google.colab import drive
from pathlib import Path

drive.mount("/content/drive")
DRIVE_ROOT = Path(f"/content/drive/MyDrive/{DRIVE_FOLDER}")
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
print(f"Drive folder: {DRIVE_ROOT}")
```

**Cell 5 (markdown):**

```
## GPU
```

**Cell 6 (code):**

```python
import torch

assert torch.cuda.is_available(), "No CUDA GPU. Runtime → Change runtime type → T4 GPU"
gpu_name = torch.cuda.get_device_name(0)
print(f"GPU: {gpu_name}")
print(f"CUDA: {torch.version.cuda}")
print(f"cuDNN: {torch.backends.cudnn.version()}")
print(f"torch: {torch.__version__}")
if "T4" not in gpu_name:
    print(f"WARNING: expected T4, got {gpu_name}. Benchmarks will not be comparable across the team.")
```

**Cell 7 (markdown):**

```
## Pinned dependencies

Colab pre-installs `torch`/`torchvision`; if versions don't match below, results may differ from the team baseline.
```

**Cell 8 (code):**

```python
!pip install -q transformers==4.46.3 timm==1.0.11 pycocotools==2.0.8 matplotlib==3.9.2 pandas==2.2.3

import importlib
expected = {"torch": "2.4.1", "torchvision": "0.19.1"}
for pkg, want in expected.items():
    got = importlib.import_module(pkg).__version__
    flag = "OK" if got.startswith(want) else "MISMATCH"
    print(f"{flag}: {pkg} got {got}, expected {want}")
```

**Cell 9 (markdown):**

```
## Clone repo
```

**Cell 10 (code):**

```python
import os, sys, subprocess

assert GITLAB_REPO_URL, "Set GITLAB_REPO_URL in the config cell at the top."
PROJECT_ROOT = "/content/project-dsai"
if not os.path.exists(PROJECT_ROOT):
    subprocess.check_call(["git", "clone", "--depth", "1", "--branch", BRANCH, GITLAB_REPO_URL, PROJECT_ROOT])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ["PROJECT_ROOT"] = PROJECT_ROOT
print(f"PROJECT_ROOT = {PROJECT_ROOT}")
```

**Cell 11 (markdown):**

```
## Stack smoke test (optional)

If you've already run `01_loop_bench`, `02_coco_loader`, and `03_coco_eval` in a prior Colab session, their Export cells wrote the `.py` files and the imports below should succeed.
```

**Cell 12 (code):**

```python
import importlib
for mod in ["utils.loop_bench", "utils.coco_loader", "utils.coco_eval"]:
    try:
        importlib.import_module(mod)
        print(f"OK: {mod}")
    except ModuleNotFoundError:
        print(f"missing: {mod} — run the notebook that exports it")
```

**Cell 13 (markdown):**

```
You're good. Open `01_loop_bench.ipynb`, `02_coco_loader.ipynb`, or `03_coco_eval.ipynb` next.
```

- [ ] **Step: Verify JSON validity**

```bash
python -c "import json; json.load(open('utils/notebooks/00_setup_colab.ipynb'))"
```

Expected: no output, exit 0.

- [ ] **Step: Commit**

```bash
git add utils/notebooks/00_setup_colab.ipynb
git commit -m "feat(utils): add 00_setup_colab.ipynb bootstrap notebook"
```

---

## Task 2: 01_loop_bench.ipynb

**Files:**
- Create: `utils/notebooks/01_loop_bench.ipynb`

7 cells.

**Cell 1 (markdown):**

```
# 01 — Inference Loop Benchmark

Builds and exports `utils.loop_bench.benchmark_inference()`, the team's canonical micro-benchmark for object detectors.

**What it measures:**
- `mean_ms`, `std_ms` — central tendency and spread over `n_iters` timed runs
- `p50`, `p95`, `p99` — robust to outliers, useful for tail latency
- `fps` — `1000 / mean_ms`, rough throughput
- `n_iters`, `device` — provenance
```

**Cell 2 (markdown):**

```
## Why this protocol

- **50 warmup iters** — first calls trigger cuDNN autotuner picking the fastest kernels for the input shape; we throw these away.
- **1000 timed iters** — the mean stabilizes around 30–100 iters, but p99 needs a fatter sample.
- **`torch.cuda.synchronize()`** — CUDA launches are async. Without sync, you'd time the launch, not the kernel.
- **`torch.cuda.Event(enable_timing=True)`** — sub-millisecond resolution from the GPU's own clock. `time.perf_counter()` is CPU-side and noisier on fast kernels.
- **`torch.inference_mode()`** — disables autograd graph creation entirely. Slightly faster than `torch.no_grad()`.

We also do a one-shot profiler trace on the warmup pass and warn if any op fell back to CPU.
```

**Cell 3 (code):**

```python
import random, numpy as np, torch

def seed_all(seed: int = 42) -> int:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return seed

print(f"seed = {seed_all(42)}")
```

**Cell 4 (code — uses `%%writefile`):**

```python
%%writefile $PROJECT_ROOT/utils/loop_bench.py
"""Inference micro-benchmark for object detectors. Source of truth: utils/notebooks/01_loop_bench.ipynb."""
from __future__ import annotations
import numpy as np
import torch


def benchmark_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    n_warmup: int = 50,
    n_iters: int = 1000,
) -> dict:
    """Time `n_iters` forward passes; report mean/std/p50/p95/p99/fps in ms."""
    assert torch.cuda.is_available(), "benchmark_inference requires CUDA"
    device = next(model.parameters()).device
    input_tensor = input_tensor.to(device)
    model.eval()

    # CPU-fallback check, one-shot
    with torch.inference_mode():
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            _ = model(input_tensor)
        cpu_ops = [
            e.key for e in prof.key_averages()
            if e.device_type == torch.profiler.DeviceType.CPU and "aten::" in e.key
        ]
        if cpu_ops:
            print(f"WARNING: {len(cpu_ops)} aten ops ran on CPU (first few: {cpu_ops[:3]})")

    with torch.inference_mode():
        for _ in range(n_warmup):
            _ = model(input_tensor)
        torch.cuda.synchronize()

        starts = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
        ends   = [torch.cuda.Event(enable_timing=True) for _ in range(n_iters)]
        for i in range(n_iters):
            starts[i].record()
            _ = model(input_tensor)
            ends[i].record()
        torch.cuda.synchronize()
        times_ms = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)])

    return {
        "mean_ms": float(times_ms.mean()),
        "std_ms":  float(times_ms.std()),
        "p50":     float(np.percentile(times_ms, 50)),
        "p95":     float(np.percentile(times_ms, 95)),
        "p99":     float(np.percentile(times_ms, 99)),
        "fps":     float(1000.0 / times_ms.mean()),
        "n_iters": n_iters,
        "device":  str(device),
    }
```

**Cell 5 (code):**

```python
%run -i $PROJECT_ROOT/utils/loop_bench.py
```

**Cell 6 (markdown):**

```
## Smoke test: ResNet-50

A torchvision ResNet-50 on a random (1, 3, 224, 224) tensor — small and stable enough to validate the harness without depending on COCO.
```

**Cell 7 (code):**

```python
from torchvision.models import resnet50, ResNet50_Weights

model = resnet50(weights=ResNet50_Weights.DEFAULT).cuda().eval()
x = torch.randn(1, 3, 224, 224, device="cuda")
result = benchmark_inference(model, x, n_warmup=50, n_iters=1000)
print(result)
assert 1.0 < result["mean_ms"] < 50.0, f"ResNet-50 mean_ms out of expected range: {result['mean_ms']}"
print("OK: ResNet-50 mean_ms within sane range for T4")
```

- [ ] **Step: Verify JSON validity**

```bash
python -c "import json; json.load(open('utils/notebooks/01_loop_bench.ipynb'))"
```

- [ ] **Step: Commit**

```bash
git add utils/notebooks/01_loop_bench.ipynb
git commit -m "feat(utils): add 01_loop_bench notebook and export contract"
```

---

## Task 3: 02_coco_loader.ipynb

**Files:**
- Create: `utils/notebooks/02_coco_loader.ipynb`

9 cells.

**Cell 1 (markdown):**

```
# 02 — COCO val2017 loader

Builds and exports `utils.coco_loader.get_coco_val_subset()` and `get_fixed_image()`.

**COCO val2017:** 5000 images with object detection annotations (80 categories). Each annotation has `image_id`, `category_id`, `bbox` (COCO format: x, y, w, h, absolute), `area`, `iscrowd`, segmentation.

**Why subsample:** evaluating all 5000 images for 20–30 models on Colab T4 is hours. A fixed 2000-image subset gives statistically meaningful mAP (within ±1 of full-set mAP for most models) at a fraction of the time.

**Why fixed seed:** all 6 teammates must benchmark on the same images, or numbers are not comparable.
```

**Cell 2 (markdown):**

````
## Drive folder layout

```
/content/drive/MyDrive/dsai_coco/
├── val2017/                              ← 5000 images, unzipped
├── annotations/instances_val2017.json
└── .cache/                                ← zips, kept for re-extract
```

If you ran `00_setup_colab.ipynb` first, Drive is already mounted and `DRIVE_ROOT` is `/content/drive/MyDrive/dsai_coco/`.
````

**Cell 3 (code):**

```python
import random, numpy as np, torch
from pathlib import Path

def seed_all(seed: int = 42) -> int:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return seed
print(f"seed = {seed_all(42)}")

DRIVE_ROOT = Path("/content/drive/MyDrive/dsai_coco")
DRIVE_ROOT.mkdir(parents=True, exist_ok=True)
(DRIVE_ROOT / ".cache").mkdir(exist_ok=True)
```

**Cell 4 (code):**

```python
import subprocess

URLS = {
    "val2017.zip":                  "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

def ensure_coco():
    img_dir = DRIVE_ROOT / "val2017"
    ann_file = DRIVE_ROOT / "annotations" / "instances_val2017.json"
    if img_dir.exists() and ann_file.exists():
        n_imgs = sum(1 for _ in img_dir.glob("*.jpg"))
        print(f"COCO already extracted on Drive: {n_imgs} images, {ann_file}")
        return
    for fname, url in URLS.items():
        dest = DRIVE_ROOT / ".cache" / fname
        if not dest.exists():
            print(f"downloading {fname}")
            subprocess.check_call(["wget", "-c", url, "-O", str(dest)])
    # SHA256 verification placeholder — pin hashes after first verified download
    if not img_dir.exists():
        subprocess.check_call(["unzip", "-q", str(DRIVE_ROOT / ".cache" / "val2017.zip"), "-d", str(DRIVE_ROOT)])
    if not ann_file.exists():
        subprocess.check_call(["unzip", "-q", str(DRIVE_ROOT / ".cache" / "annotations_trainval2017.zip"), "-d", str(DRIVE_ROOT)])
    print("COCO ready on Drive")

ensure_coco()
```

**Cell 5 (markdown):**

```
## The dataset class
```

**Cell 6 (code — uses `%%writefile`):**

```python
%%writefile $PROJECT_ROOT/utils/coco_loader.py
"""COCO val2017 fixed-seed subset loader. Source of truth: utils/notebooks/02_coco_loader.ipynb."""
from __future__ import annotations
import random
from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as TF

DRIVE_ROOT = Path("/content/drive/MyDrive/dsai_coco")
IMG_DIR = DRIVE_ROOT / "val2017"
ANN_FILE = DRIVE_ROOT / "annotations" / "instances_val2017.json"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class CocoSubsetDataset(Dataset):
    def __init__(self, n_images: int = 2000, seed: int = 42, shortest_side: int = 800):
        if not IMG_DIR.exists() or not ANN_FILE.exists():
            raise FileNotFoundError(
                f"COCO not found at {DRIVE_ROOT}. "
                f"Run cell 4 of utils/notebooks/02_coco_loader.ipynb to download."
            )
        self.base = CocoDetection(str(IMG_DIR), str(ANN_FILE))
        all_ids = sorted(self.base.ids)
        rng = random.Random(seed)
        self.ids = sorted(rng.sample(all_ids, min(n_images, len(all_ids))))
        self._id_to_pos = {iid: pos for pos, iid in enumerate(self.base.ids)}
        self.shortest_side = shortest_side

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        img_id = self.ids[i]
        pil_img, target = self.base[self._id_to_pos[img_id]]
        w, h = pil_img.size
        scale = self.shortest_side / min(h, w)
        new_h, new_w = int(round(h * scale)), int(round(w * scale))
        pil_img = pil_img.resize((new_w, new_h))
        tensor = TF.to_tensor(pil_img)
        tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
        return tensor, {"annotations": target, "orig_size": (h, w), "resized_size": (new_h, new_w)}, img_id


def get_coco_val_subset(n_images: int = 2000) -> Dataset:
    return CocoSubsetDataset(n_images=n_images, seed=42)


def get_fixed_image() -> torch.Tensor:
    """Canonical (1, 3, H, W) image for loop_bench cross-team consistency. seed=42, index 0."""
    ds = CocoSubsetDataset(n_images=1, seed=42)
    img, _, _ = ds[0]
    return img.unsqueeze(0)
```

**Cell 7 (code):**

```python
%run -i $PROJECT_ROOT/utils/coco_loader.py
```

**Cell 8 (markdown):**

```
## Smoke test
```

**Cell 9 (code):**

```python
ds = get_coco_val_subset(n_images=100)
print(f"len: {len(ds)}")
for i in range(5):
    img, target, image_id = ds[i]
    print(f"  i={i}  image_id={image_id}  shape={tuple(img.shape)}  "
          f"n_anns={len(target['annotations'])}  orig={target['orig_size']}")
    assert 0 < image_id < 1_000_000, f"image_id {image_id} out of valid COCO range"
print("OK")
```

- [ ] **Step: Verify JSON validity**

```bash
python -c "import json; json.load(open('utils/notebooks/02_coco_loader.ipynb'))"
```

- [ ] **Step: Commit**

```bash
git add utils/notebooks/02_coco_loader.ipynb
git commit -m "feat(utils): add 02_coco_loader notebook and export contract"
```

---

## Task 4: 03_coco_eval.ipynb

**Files:**
- Create: `utils/notebooks/03_coco_eval.ipynb`

7 cells.

**Cell 1 (markdown):**

```
# 03 — COCO mAP evaluation

Builds and exports `utils.coco_eval.evaluate_map()`.

**What mAP means:** Mean Average Precision averaged over IoU thresholds 0.5, 0.55, ..., 0.95 (10 thresholds), and over 80 COCO categories. `mAP_50` is the IoU=0.5 slice; `mAP_75` is the strict IoU=0.75 slice. `_small`/`_medium`/`_large` partition by box area (<32², 32²–96², >96²).

**Why pycocotools:** the official COCO eval implementation. Awkward API (you write predictions to a JSON file, then it loads it back) but it's the canonical reference — paper numbers all use it.
```

**Cell 2 (markdown):**

```
## Output-adapter pattern

Different detector families output detections in different formats:

- **torchvision**: list of dicts with `boxes` (xyxy absolute), `labels`, `scores`. Categories are torchvision's 91-class index.
- **HuggingFace DETR family**: `out.logits` (B, Q, 91) + `out.pred_boxes` (B, Q, 4) in cxcywh normalized.
- **YOLO / ultralytics**: per-image tensor (N, 6) = xyxy + conf + cls. Categories are COCO's 80-class index.

`evaluate_map(model, dataset, output_adapter)` calls `model(...)`, then `output_adapter(outputs, image_ids, image_sizes_hw) → list[{"image_id", "category_id", "bbox": [x,y,w,h], "score"}]`.

Three built-in adapters are provided. Custom detectors: write your own adapter to the signature.
```

**Cell 3 (code):**

```python
import random, numpy as np, torch
def seed_all(seed: int = 42) -> int:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    return seed
print(f"seed = {seed_all(42)}")
```

**Cell 4 (code — uses `%%writefile`):**

```python
%%writefile $PROJECT_ROOT/utils/coco_eval.py
"""COCO mAP evaluation with model-family output adapters. Source of truth: utils/notebooks/03_coco_eval.ipynb."""
from __future__ import annotations
import io, json, tempfile, contextlib
from pathlib import Path
from typing import Callable
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def torchvision_detection_adapter(outputs, image_ids, image_sizes_hw):
    """torchvision output: list[{'boxes': (N,4) xyxy abs, 'labels': (N,), 'scores': (N,)}]."""
    coco_preds = []
    for out, img_id in zip(outputs, image_ids):
        boxes = out["boxes"].detach().cpu().numpy()
        for (x1, y1, x2, y2), label, score in zip(boxes, out["labels"].tolist(), out["scores"].tolist()):
            coco_preds.append({
                "image_id": int(img_id), "category_id": int(label),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })
    return coco_preds


def detr_adapter(outputs, image_ids, image_sizes_hw, score_thr: float = 0.0):
    """HF DETR-family: out.logits (B,Q,C+1), out.pred_boxes (B,Q,4) cxcywh normalized."""
    logits, boxes = outputs.logits, outputs.pred_boxes
    probs = logits.softmax(-1)[..., :-1]  # drop "no object" class
    scores, labels = probs.max(-1)
    coco_preds = []
    for b, img_id in enumerate(image_ids):
        h, w = image_sizes_hw[b]
        cx, cy, bw, bh = boxes[b].unbind(-1)
        x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
        bw_abs = bw * w; bh_abs = bh * h
        for i in range(boxes.shape[1]):
            s = float(scores[b, i])
            if s < score_thr:
                continue
            coco_preds.append({
                "image_id": int(img_id), "category_id": int(labels[b, i]),
                "bbox": [float(x1[i]), float(y1[i]), float(bw_abs[i]), float(bh_abs[i])],
                "score": s,
            })
    return coco_preds


def yolo_adapter(outputs, image_ids, image_sizes_hw):
    """ultralytics: per-image tensor (N,6) = xyxy + conf + cls, already absolute."""
    coco_preds = []
    for det, img_id in zip(outputs, image_ids):
        if det is None or len(det) == 0:
            continue
        for x1, y1, x2, y2, conf, cls in det.detach().cpu().tolist():
            coco_preds.append({
                "image_id": int(img_id), "category_id": int(cls),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(conf),
            })
    return coco_preds


def evaluate_map(model, dataset, output_adapter: Callable, ann_file: str | None = None) -> dict:
    if ann_file is None:
        ann_file = str(Path("/content/drive/MyDrive/dsai_coco/annotations/instances_val2017.json"))
    device = next(model.parameters()).device
    model.eval()

    all_preds = []
    with torch.inference_mode():
        for img, target, image_id in dataset:
            x = img.unsqueeze(0).to(device)
            outputs = model(x)
            h, w = target["orig_size"]
            # torchvision returns list[dict]; DETR returns an object with .logits/.pred_boxes;
            # YOLO wrappers vary. The adapter must know what its model returns.
            preds = output_adapter(outputs, [image_id], [(h, w)])
            all_preds.extend(preds)

    empty = {"mAP": 0.0, "mAP_50": 0.0, "mAP_75": 0.0,
             "mAP_small": 0.0, "mAP_medium": 0.0, "mAP_large": 0.0, "n_predictions": 0}
    if not all_preds:
        return empty

    coco_gt = COCO(ann_file)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(all_preds, f)
        pred_file = f.name
    coco_dt = coco_gt.loadRes(pred_file)
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = sorted({p["image_id"] for p in all_preds})
    with contextlib.redirect_stdout(io.StringIO()):
        coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
    s = coco_eval.stats
    return {
        "mAP":        float(s[0]),
        "mAP_50":     float(s[1]),
        "mAP_75":     float(s[2]),
        "mAP_small":  float(s[3]),
        "mAP_medium": float(s[4]),
        "mAP_large":  float(s[5]),
        "n_predictions": len(all_preds),
    }
```

**Cell 5 (code):**

```python
%run -i $PROJECT_ROOT/utils/coco_loader.py
%run -i $PROJECT_ROOT/utils/coco_eval.py
```

**Cell 6 (markdown):**

```
## Smoke test: Faster R-CNN R50-FPN

50 images is small. Published mAP_50 for Faster R-CNN R50-FPN is ~0.59 on full val; the 50-image subsample band is wide.
```

**Cell 7 (code):**

```python
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights

model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT).cuda().eval()
ds = get_coco_val_subset(n_images=50)
result = evaluate_map(model, ds, output_adapter=torchvision_detection_adapter)
print(result)
assert 0.30 < result["mAP_50"] < 0.80, f"mAP_50 out of sane range: {result['mAP_50']}"
print("OK: Faster R-CNN mAP_50 in plausible range")
```

- [ ] **Step: Verify JSON validity**

```bash
python -c "import json; json.load(open('utils/notebooks/03_coco_eval.ipynb'))"
```

- [ ] **Step: Commit**

```bash
git add utils/notebooks/03_coco_eval.ipynb
git commit -m "feat(utils): add 03_coco_eval notebook and export contract"
```

---

## Task 5: utils/notebooks/README.md

**Files:**
- Create: `utils/notebooks/README.md`

Content:

````markdown
# utils/notebooks

Colab-runnable notebooks that build and export the team's shared benchmarking utilities.

## Workflow

1. Open `00_setup_colab.ipynb` in Colab. Paste the GitLab repo URL in the config cell. Run all cells.
2. Open any of `01_loop_bench.ipynb`, `02_coco_loader.ipynb`, `03_coco_eval.ipynb` (any order; `03` calls `get_coco_val_subset` from `02` so 02's Export cell must run first).
3. Each notebook's Export cell (`%%writefile`) writes the canonical `.py` to `utils/`. After that, any teammate can `from utils.loop_bench import benchmark_inference` etc. anywhere in the repo.

## Source-of-truth rule

**The notebooks are canonical.** The `.py` files are *generated artifacts*. To change `benchmark_inference`, edit the `%%writefile` cell in `01_loop_bench.ipynb`, re-run it, and commit both the notebook and the regenerated `.py`.

Never edit `utils/loop_bench.py` (or `coco_loader.py`, `coco_eval.py`) directly — your change will be silently overwritten next time someone re-runs the notebook.

## Drive folder

```
/content/drive/MyDrive/dsai_coco/
├── val2017/
├── annotations/instances_val2017.json
```

Everyone uses the same path. ~1.5 GB total; downloaded once per teammate.

## Pinned versions

```
torch==2.4.1
torchvision==0.19.1
transformers==4.46.3
timm==1.0.11
pycocotools==2.0.8
matplotlib==3.9.2
pandas==2.2.3
```

Colab pre-installs `torch`/`torchvision`. `00_setup_colab.ipynb` warns on mismatch.

## Troubleshooting

- **`FileNotFoundError` for COCO**: you skipped the download cell. Run cell 4 of `02_coco_loader.ipynb`.
- **`mean_ms` is 200ms+**: you forgot to call `.cuda()` on the model. Check `result["device"]`.
- **`mAP_50` is 0.0**: your adapter is returning zero predictions or wrong category IDs. Print one prediction dict and compare to the model's docs.
- **`ModuleNotFoundError: utils.loop_bench`**: you haven't run the relevant Export cell, or `PROJECT_ROOT` isn't on `sys.path`. Re-run `00_setup_colab.ipynb`'s clone cell.
````

- [ ] **Step: Commit**

```bash
git add utils/notebooks/README.md
git commit -m "docs(utils): add notebooks workflow README"
```

---

## Task 6: Final branch review

- [ ] **Step 1: Verify all four notebooks parse as JSON**

```bash
python -c "import json; [json.load(open(p)) for p in ['utils/notebooks/00_setup_colab.ipynb','utils/notebooks/01_loop_bench.ipynb','utils/notebooks/02_coco_loader.ipynb','utils/notebooks/03_coco_eval.ipynb']]; print('all valid')"
```

- [ ] **Step 2: Confirm `.py` outputs are NOT committed (they're generated)**

```bash
git ls-files utils/ | grep -E 'utils/(loop_bench|coco_loader|coco_eval)\.py'
```

Expected: empty output. If anything matches, remove it: `git rm` + recommit.

- [ ] **Step 3: Dispatch final code-quality reviewer**

Per superpowers:subagent-driven-development, after all tasks complete, dispatch a general-purpose agent to do a holistic review of the branch's new commits.

## Self-Review Notes

**Spec coverage:**
- ✅ All three utility functions specified with signatures
- ✅ Four notebooks scoped, each cell described with content
- ✅ Drive caching documented (idempotent download)
- ✅ Reproducibility (seed_all in every notebook)
- ✅ Pinned deps in setup notebook + requirements documented in README
- ✅ Export-cell pattern (single source of truth)
- ✅ Three built-in adapters for the contract

**Placeholders:** None except the documented SHA256 follow-up, which is explicitly called out in the spec's Risks section as a "pin on first run" follow-up — not a plan failure.

**Type consistency:**
- `benchmark_inference` returns the dict keys consistently referenced in cell 7's smoke assertion
- `get_coco_val_subset` returns `CocoSubsetDataset` (subclass of `Dataset`) — usable everywhere a `Dataset` is expected
- `evaluate_map` return-key set is referenced consistently in Task 4 cell 7 and the troubleshooting README section
- Adapter signature `(outputs, image_ids, image_sizes_hw)` is consistent across all three built-in adapters and the `evaluate_map` call site
