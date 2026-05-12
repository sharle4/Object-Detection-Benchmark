# DETR-Family Loader Scaffolding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stand up five DETR-family loaders (DETR R50, Deformable DETR R50, Conditional DETR R50, DAB-DETR R50, DN-DETR R50) under `models/detr/`, each exposing a uniform `load_model()` function and a `__main__` smoke check, plus a pinned `requirements-detr.txt` and a summary `README.md`.

**Architecture:** Each model lives in its own subdirectory under `models/detr/`. Four use HuggingFace `transformers` for both architecture and weights; DN-DETR uses the official IDEA-Research repo as a git submodule with weights downloaded from Google Drive. `load.py` files are self-contained (only depend on `torch` + `transformers`, plus the vendored repo for DN-DETR) — they do NOT import from the team's shared `utils/` package, which is being built in parallel.

**Tech Stack:** Python 3.11, PyTorch 2.4.1 (CUDA 12.1), transformers 4.46.3, timm 1.0.11, torchvision 0.19.1, pycocotools 2.0.8. Target hardware: NVIDIA T4 GPU on Google Colab; falls back to CPU when CUDA is unavailable so tasks can be run locally on Windows 11 for smoke checks.

**Spec:** `docs/superpowers/specs/2026-05-08-detr-loaders-design.md`

---

## File Structure

| Path | Purpose |
|---|---|
| `README.md` | Edit: fix "tpu4 google collab" → "T4 GPU (Google Colab)" |
| `models/detr/README.md` | Create: summary table for all 5 models + DN-DETR setup section |
| `models/detr/requirements-detr.txt` | Create: pinned deps for the 4 HF models |
| `models/detr/detr_r50/load.py` | Create: HF `facebook/detr-resnet-50` |
| `models/detr/conditional_detr_r50/load.py` | Create: HF `microsoft/conditional-detr-resnet-50` |
| `models/detr/deformable_detr_r50/load.py` | Create: HF `SenseTime/deformable-detr` |
| `models/detr/dab_detr_r50/load.py` | Create: HF `IDEA-Research/dab-detr-resnet-50` |
| `models/detr/dn_detr_r50/load.py` | Create: imports from vendor/, loads checkpoint.pth |
| `models/detr/dn_detr_r50/.gitignore` | Create: ignore `checkpoints/*.pth` |
| `models/detr/dn_detr_r50/vendor/` | Submodule: github.com/IDEA-Research/DN-DETR |
| `.gitmodules` | Auto-created by `git submodule add` |

No `__init__.py` files needed — Python 3.11 namespace packages are sufficient for `python -m models.detr.<model>.load` invocation.

No test files under `tests/`. The `__main__` block in each `load.py` IS the smoke test, since running it requires downloading weights (~150–250 MB per model) and ideally a GPU — both are unfit for CI but acceptable for one-off manual runs.

---

### Task 0: Repo prep — README typo fix and requirements file

**Files:**
- Modify: `README.md` (line 14)
- Create: `models/detr/requirements-detr.txt`

- [ ] **Step 0.1: Fix the README hardware typo**

Read `README.md` first to confirm exact line content, then apply this edit:

```
- benchmark different models and see the 'faster' and more efficient ones on a tpu4 (google collab
- )
+ benchmark different models and see the 'faster' and more efficient ones on a T4 GPU (Google Colab)
```

- [ ] **Step 0.2: Create the pinned requirements file**

Create `models/detr/requirements-detr.txt` with exactly this content:

```
torch==2.4.1
torchvision==0.19.1
transformers==4.46.3
timm==1.0.11
pycocotools==2.0.8
```

- [ ] **Step 0.3: Verify**

Run: `cat models/detr/requirements-detr.txt && grep -n "T4 GPU" README.md`
Expected: requirements file prints with all 5 lines; grep finds the fixed line in README.

- [ ] **Step 0.4: Commit**

```bash
git add README.md models/detr/requirements-detr.txt
git commit -m "chore(detr): fix hardware target typo and add pinned deps"
```

---

### Task 1: DETR R50 loader

**Files:**
- Create: `models/detr/detr_r50/load.py`

- [ ] **Step 1.1: Write `load.py`**

Create `models/detr/detr_r50/load.py` with this exact content:

```python
"""Loader for DETR R50, COCO-pretrained, via HuggingFace transformers."""
import torch
from transformers import DetrForObjectDetection

MODEL_ID = "facebook/detr-resnet-50"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DETR R50 in eval mode, on CUDA if available."""
    model = DetrForObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {MODEL_ID}")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(pixel_values=x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
```

- [ ] **Step 1.2: Run the smoke check**

Run: `python -m models.detr.detr_r50.load`
Expected output (numbers approximate):
```
model: facebook/detr-resnet-50
device: cuda:0   (or cpu if no GPU)
params: 41.5M
logits: (1, 100, 92)
pred_boxes: (1, 100, 4)
```

If it fails with a `transformers` import error, ensure the requirements from Task 0 are installed:
`pip install -r models/detr/requirements-detr.txt`

- [ ] **Step 1.3: Commit**

```bash
git add models/detr/detr_r50/load.py
git commit -m "feat(detr): add DETR R50 loader"
```

---

### Task 2: Conditional DETR R50 loader

**Files:**
- Create: `models/detr/conditional_detr_r50/load.py`

- [ ] **Step 2.1: Write `load.py`**

Create `models/detr/conditional_detr_r50/load.py` with this exact content:

```python
"""Loader for Conditional DETR R50, COCO-pretrained, via HuggingFace transformers."""
import torch
from transformers import ConditionalDetrForObjectDetection

MODEL_ID = "microsoft/conditional-detr-resnet-50"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained Conditional DETR R50 in eval mode, on CUDA if available."""
    model = ConditionalDetrForObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {MODEL_ID}")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(pixel_values=x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
```

- [ ] **Step 2.2: Run the smoke check**

Run: `python -m models.detr.conditional_detr_r50.load`
Expected: prints params ≈ 43–44M, logits shape `(1, 300, 91)`, pred_boxes shape `(1, 300, 4)`.

- [ ] **Step 2.3: Commit**

```bash
git add models/detr/conditional_detr_r50/load.py
git commit -m "feat(detr): add Conditional DETR R50 loader"
```

---

### Task 3: Deformable DETR R50 loader

**Files:**
- Create: `models/detr/deformable_detr_r50/load.py`

- [ ] **Step 3.1: Write `load.py`**

Create `models/detr/deformable_detr_r50/load.py` with this exact content:

```python
"""Loader for Deformable DETR R50, COCO-pretrained, via HuggingFace transformers."""
import torch
from transformers import DeformableDetrForObjectDetection

MODEL_ID = "SenseTime/deformable-detr"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained Deformable DETR R50 in eval mode, on CUDA if available."""
    model = DeformableDetrForObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {MODEL_ID}")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(pixel_values=x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
```

- [ ] **Step 3.2: Run the smoke check**

Run: `python -m models.detr.deformable_detr_r50.load`
Expected: prints params ≈ 40–41M, logits shape `(1, 300, 91)`, pred_boxes shape `(1, 300, 4)`.

Note: HF's port uses a pure-PyTorch implementation of the multi-scale deformable attention op. No CUDA op compile step is needed.

- [ ] **Step 3.3: Commit**

```bash
git add models/detr/deformable_detr_r50/load.py
git commit -m "feat(detr): add Deformable DETR R50 loader"
```

---

### Task 4: DAB-DETR R50 loader

**Files:**
- Create: `models/detr/dab_detr_r50/load.py`

- [ ] **Step 4.1: Write `load.py`**

Create `models/detr/dab_detr_r50/load.py` with this exact content:

```python
"""Loader for DAB-DETR R50, COCO-pretrained, via HuggingFace transformers (>=4.46)."""
import torch
from transformers import DabDetrForObjectDetection

MODEL_ID = "IDEA-Research/dab-detr-resnet-50"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DAB-DETR R50 in eval mode, on CUDA if available."""
    model = DabDetrForObjectDetection.from_pretrained(MODEL_ID)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {MODEL_ID}")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(pixel_values=x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
```

- [ ] **Step 4.2: Run the smoke check**

Run: `python -m models.detr.dab_detr_r50.load`
Expected: prints params ≈ 43–44M, logits and pred_boxes shapes consistent with `(1, num_queries, ...)`.

If the import `from transformers import DabDetrForObjectDetection` fails, your installed `transformers` version is older than 4.46. Re-run `pip install -r models/detr/requirements-detr.txt` to upgrade.

- [ ] **Step 4.3: Commit**

```bash
git add models/detr/dab_detr_r50/load.py
git commit -m "feat(detr): add DAB-DETR R50 loader"
```

---

### Task 5: DN-DETR submodule and checkpoint plumbing

**Files:**
- Create: submodule at `models/detr/dn_detr_r50/vendor/`
- Modify: `.gitmodules` (auto-created)
- Create: `models/detr/dn_detr_r50/.gitignore`

- [ ] **Step 5.1: Add the submodule**

```bash
git submodule add https://github.com/IDEA-Research/DN-DETR.git models/detr/dn_detr_r50/vendor
git submodule update --init --recursive
```

- [ ] **Step 5.2: Pin the submodule to a specific commit**

```bash
cd models/detr/dn_detr_r50/vendor
git rev-parse HEAD   # capture the commit SHA, paste it into the README in Task 7
cd ../../../..
```

Record the SHA for use in Task 7's README.

- [ ] **Step 5.3: Inspect the vendor repo to find the correct factory**

Read `models/detr/dn_detr_r50/vendor/models/__init__.py` to identify the exported `build` function and its expected `args` namespace shape. The R50 12-epoch checkpoint at 44.1 mAP corresponds to the DN-DAB-DETR variant (file: `models/detr/dn_detr_r50/vendor/models/dn_dab_detr.py`).

Note for the implementer: the vendored repo's `build()` takes an `argparse.Namespace`-like object. The minimal required attributes can be cribbed from `vendor/main.py`'s `get_args_parser()` defaults — capture them as a small dict-to-Namespace helper inside `load.py`.

- [ ] **Step 5.4: Create the .gitignore for checkpoints**

Create `models/detr/dn_detr_r50/.gitignore`:

```
checkpoints/
```

- [ ] **Step 5.5: Verify**

Run: `git submodule status && cat models/detr/dn_detr_r50/.gitignore`
Expected: submodule status line shows the path with a SHA prefix; gitignore prints `checkpoints/`.

- [ ] **Step 5.6: Commit**

```bash
git add .gitmodules models/detr/dn_detr_r50/.gitignore models/detr/dn_detr_r50/vendor
git commit -m "feat(detr): vendor DN-DETR repo as submodule"
```

---

### Task 6: DN-DETR R50 loader

**Files:**
- Create: `models/detr/dn_detr_r50/load.py`
- Manual (not committed): place `checkpoint.pth` into `models/detr/dn_detr_r50/checkpoints/`

- [ ] **Step 6.1: Download the checkpoint locally**

The DN-DAB-DETR R50 12-epoch checkpoint (44.1 mAP) is hosted on Google Drive. Find the link and `<FILE_ID>` in the **vendor repo's README** (`models/detr/dn_detr_r50/vendor/README.md`, "Model Zoo" section — look for the `R50, 12 epochs` row).

```bash
mkdir -p models/detr/dn_detr_r50/checkpoints
pip install gdown
gdown <FILE_ID> -O models/detr/dn_detr_r50/checkpoints/checkpoint.pth
```

Do NOT commit the `.pth` file — it's covered by the gitignore from Task 5.

- [ ] **Step 6.2: Write `load.py`**

Create `models/detr/dn_detr_r50/load.py` with this exact content. The `_minimal_args()` helper supplies only the attributes the vendor's `build()` actually reads — copy any additional attribute the vendor errors on into this dict.

```python
"""Loader for DN-DETR R50 from vendored IDEA-Research/DN-DETR repo + Google Drive checkpoint."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

VENDOR = Path(__file__).parent / "vendor"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "checkpoint.pth"
sys.path.insert(0, str(VENDOR))

from models.dn_dab_detr import build_dab_detr  # noqa: E402


def _minimal_args() -> SimpleNamespace:
    """Minimum args namespace required by build_dab_detr; cribbed from vendor/main.py defaults."""
    return SimpleNamespace(
        num_classes=91, num_queries=300, hidden_dim=256, position_embedding="sine",
        pe_temperatureH=20, pe_temperatureW=20, enc_layers=6, dec_layers=6,
        dim_feedforward=2048, dropout=0.0, nheads=8, num_patterns=0,
        random_refpoints_xy=False, transformer_activation="prelu", batch_norm_type="FrozenBatchNorm2d",
        backbone="resnet50", dilation=False, masks=False, aux_loss=True,
        bbox_embed_diff_each_layer=False, lr_backbone=1e-5,
        scalar=5, label_noise_scale=0.2, box_noise_scale=0.4, num_select=300,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DN-DETR R50 in eval mode, on CUDA if available."""
    model, _, _ = build_dab_detr(_minimal_args())
    state = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: DN-DETR R50 (vendored)")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    mask = torch.zeros(1, 800, 1200, dtype=torch.bool, device=device)
    with torch.no_grad():
        out = model(samples=(x, mask)) if False else model(x)
    keys = list(out.keys()) if isinstance(out, dict) else []
    print(f"output keys: {keys}")
```

Note for the implementer: the exact forward call (`model(x)` vs `model(samples=NestedTensor(x, mask))`) depends on whether the vendor's model wraps inputs internally. If `model(x)` raises about missing `mask`, switch to:

```python
from util.misc import NestedTensor  # vendor/util/misc.py
samples = NestedTensor(x, mask)
out = model(samples)
```

The vendor's NestedTensor expects mask shape `(B, H, W)` of bool, where `True` indicates padding.

- [ ] **Step 6.3: Run the smoke check**

Run: `python -m models.detr.dn_detr_r50.load`
Expected: prints `params: ~48.0M`, output keys including `pred_logits` and `pred_boxes`.

If `_minimal_args()` is missing an attribute, the error message names it — add it to the namespace with a sensible default copied from `vendor/main.py`.

- [ ] **Step 6.4: Commit**

```bash
git add models/detr/dn_detr_r50/load.py
git commit -m "feat(detr): add DN-DETR R50 loader from vendored repo"
```

---

### Task 7: models/detr/README.md

**Files:**
- Create: `models/detr/README.md`

- [ ] **Step 7.1: Collect the actual numbers**

Re-run each smoke check and record the printed `params: X.XM` value. These replace the paper estimates in the table.

```bash
python -m models.detr.detr_r50.load
python -m models.detr.conditional_detr_r50.load
python -m models.detr.deformable_detr_r50.load
python -m models.detr.dab_detr_r50.load
python -m models.detr.dn_detr_r50.load
```

- [ ] **Step 7.2: Write `README.md`**

Create `models/detr/README.md` with this content. Replace `<DN_DETR_SHA>` with the SHA captured in Task 5 Step 5.2, and replace each `XX.X` param entry with the actual measured value from Step 7.1.

```markdown
# DETR-Family Loaders

Five COCO-pretrained DETR-family detectors, each exposing a uniform `load_model()` function and a `__main__` smoke check. Inference only — training is out of scope for this directory.

## Quick start

```bash
pip install -r models/detr/requirements-detr.txt
python -m models.detr.detr_r50.load   # or any other model below
```

## Models

| Model | Paper | Params | mAP COCO val2017 (paper) | Weights |
|---|---|---|---|---|
| DETR R50 | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | XX.XM | 42.0 | HF Hub: `facebook/detr-resnet-50` |
| Deformable DETR R50 | [arXiv:2010.04159](https://arxiv.org/abs/2010.04159) | XX.XM | 43.8 | HF Hub: `SenseTime/deformable-detr` |
| Conditional DETR R50 | [arXiv:2108.06152](https://arxiv.org/abs/2108.06152) | XX.XM | 43.0 | HF Hub: `microsoft/conditional-detr-resnet-50` |
| DAB-DETR R50 | [arXiv:2201.12329](https://arxiv.org/abs/2201.12329) | XX.XM | 42.2 | HF Hub: `IDEA-Research/dab-detr-resnet-50` |
| DN-DETR R50 | [arXiv:2203.01305](https://arxiv.org/abs/2203.01305) | XX.XM | 44.1 | Official repo (submodule) + Google Drive checkpoint |

mAP figures are as reported in each paper's R50 12-epoch baseline. Actual benchmark numbers will be measured against COCO val2017 by the team's `utils/coco_eval.py` harness.

## API contract

Every `load.py` exposes:

```python
def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained model in eval mode, on CUDA if available."""
```

The `__main__` block prints the parameter count and runs a forward pass on a random `(1, 3, 800, 1200)` tensor as a smoke check.

## DN-DETR setup

DN-DETR has no HuggingFace port. The official repo is vendored as a git submodule pinned to commit `<DN_DETR_SHA>`, and the COCO-pretrained R50 12-epoch checkpoint (44.1 mAP) must be downloaded from Google Drive.

```bash
# from repo root, after a fresh clone
git submodule update --init --recursive

# vendor extras (not in requirements-detr.txt because only DN-DETR needs them)
pip install scipy addict yapf submitit gdown

# checkpoint — find FILE_ID in models/detr/dn_detr_r50/vendor/README.md ("Model Zoo" -> R50, 12 epochs)
mkdir -p models/detr/dn_detr_r50/checkpoints
gdown <FILE_ID> -O models/detr/dn_detr_r50/checkpoints/checkpoint.pth
```

## Hardware target

NVIDIA T4 GPU on Google Colab (CUDA 12.1). Loaders fall back to CPU when CUDA is unavailable, which is useful for local smoke checks but produces slow forward passes — for real benchmarks always use the T4 runtime.

## Integration

`load_model()` returns an unwrapped `nn.Module`. Quantization, compilation, and other inference optimizations live in `optim/`, not here. COCO data loading and mAP evaluation live in `utils/`, owned by another teammate.
```

- [ ] **Step 7.3: Commit**

```bash
git add models/detr/README.md
git commit -m "docs(detr): add summary README"
```

---

### Task 8: Final validation pass

**Files:** none modified.

- [ ] **Step 8.1: Re-run all five smoke checks back-to-back**

```bash
python -m models.detr.detr_r50.load
python -m models.detr.conditional_detr_r50.load
python -m models.detr.deformable_detr_r50.load
python -m models.detr.dab_detr_r50.load
python -m models.detr.dn_detr_r50.load
```

Expected: each prints a `params:` line and shape lines without raising.

- [ ] **Step 8.2: Verify the load.py size constraint**

```bash
wc -l models/detr/*/load.py
```

Expected: every file ≤ 80 lines.

- [ ] **Step 8.3: Verify file structure**

```bash
ls -la models/detr/
ls models/detr/*/
git submodule status
```

Expected: 5 model dirs each with `load.py`; DN-DETR dir also has `vendor/`, `.gitignore`, and (locally only) `checkpoints/checkpoint.pth`; submodule status shows the vendor repo at the pinned SHA.

- [ ] **Step 8.4: No commit needed for Task 8** — this task is verification only.

---

## Risks and known caveats

1. **Weight downloads are slow on first run.** Each HF model is 150–250 MB; running all five smoke checks fresh will take 5–10 minutes plus disk space.
2. **DN-DETR `_minimal_args()` may need extras.** The vendored `build_dab_detr` may read attributes not listed in this plan's namespace. The error message will name the missing attribute — add it from `vendor/main.py`'s `get_args_parser()` defaults.
3. **DAB-DETR HF port maturity.** Late HF addition; if `from_pretrained` complains about missing keys, the version pin in `requirements-detr.txt` may need bumping.
4. **`(1, 3, 800, 1200)` random tensor is unnormalized.** That's fine for smoke checks (we're not measuring mAP here, just verifying the forward pass runs); real evaluation goes through HF's processor or the team's `utils/coco_loader.py`.

## Self-review

**Spec coverage** — every spec section maps to a task:
- §Directory layout → Tasks 1–6 (per model) + Task 5 (DN-DETR vendoring)
- §Public API contract → enforced in code blocks of Tasks 1–4, 6
- §`__main__` sanity check → enforced in code blocks of Tasks 1–4, 6
- §Per-model implementation notes → Tasks 1–4, 6 each implement the noted class/factory
- §requirements-detr.txt → Task 0
- §DN-DETR setup → Tasks 5, 6, plus README in Task 7
- §models/detr/README.md outline → Task 7
- §README typo fix → Task 0

**Placeholder scan** — only deliberate placeholders remain: `<FILE_ID>` (must be looked up from the vendor README at implementation time, can't be guessed in advance), `<DN_DETR_SHA>` (filled in by Task 5 Step 5.2), and the `XX.XM` param entries in the README (filled in by Task 7 Step 7.1). All other steps contain complete code or exact commands.

**Type consistency** — the `load_model() -> torch.nn.Module` signature is identical across all five files. The `__main__` blocks all print the same fields (`model:`, `device:`, `params:`, output shapes/keys). The DN-DETR loader uses `from_pretrained`-equivalent semantics via vendor build + state dict load.
