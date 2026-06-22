# DETR-Family Loader Scaffolding — Design

**Date:** 2026-05-08
**Owner:** Antoine (DETR family lead)
**Branch:** `antoine`
**Status:** Draft, awaiting review

## Goal

Stand up a uniform `load.py` interface for five DETR-family detectors so the rest of the team's benchmark harness (`utils/coco_loader.py`, `utils/coco_eval.py`, `utils/loop_bench.py`, `utils/profiling.py`) can drop in a `load_model()` call and get an evaluable, CUDA-resident `torch.nn.Module` back. No training. Inference benchmarks only, batch size 1, on Colab T4 (NVIDIA GPU, CUDA).

## Non-goals

- Training, fine-tuning, or distillation code.
- Quantization or compilation passes (those live in `optim/`).
- Dataset wiring — `load.py` files are deliberately self-contained and depend only on `torch` + `transformers` (+ vendored DN-DETR repo for that one model). The teammate owning `utils/` will wire COCO loading separately.
- TPU support. README has a typo ("tpu4 google collab"); fix it to "T4 GPU" as part of this work. TPU is out of scope.

## Models in scope

| # | Model | Paper | Params (≈) | mAP COCO val2017 (paper) | Weights source |
|---|---|---|---|---|---|
| 1 | DETR R50 | arXiv:2005.12872 | 41 M | 42.0 | HF Hub: `facebook/detr-resnet-50` |
| 2 | Deformable DETR R50 | arXiv:2010.04159 | 40 M | 43.8 (single-scale) / 46.2 (two-stage) | HF Hub: `SenseTime/deformable-detr` |
| 3 | Conditional DETR R50 | arXiv:2108.06152 | 44 M | 43.0 | HF Hub: `microsoft/conditional-detr-resnet-50` |
| 4 | DAB-DETR R50 | arXiv:2201.12329 | 44 M | 42.2 | HF Hub: `IDEA-Research/dab-detr-resnet-50` |
| 5 | DN-DETR R50 | arXiv:2203.01305 | 48 M | 44.1 | Official: github.com/IDEA-Research/DN-DETR + Google Drive checkpoint |

Param counts and mAP figures are from the original papers; the actual numbers reported by `load.py`'s `__main__` block will be the ground truth and replace these in the README once verified.

## Directory layout

```
models/detr/
├── README.md                   # summary table + DN-DETR setup
├── requirements-detr.txt       # pinned deps for the 4 HF models
├── detr_r50/
│   └── load.py
├── deformable_detr_r50/
│   └── load.py
├── conditional_detr_r50/
│   └── load.py
├── dab_detr_r50/
│   └── load.py
└── dn_detr_r50/
    ├── load.py
    ├── vendor/                 # git submodule -> IDEA-Research/DN-DETR
    ├── checkpoints/            # gitignored, holds checkpoint.pth
    └── .gitignore              # ignores checkpoints/*.pth
```

Each model lives in its own folder so model-specific files (vendor code, checkpoints, future per-model configs) have a natural home without polluting siblings.

## Public API contract

Every `load.py` exposes exactly one function with this signature:

```python
def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained model in eval mode, on CUDA if available."""
```

Behavior:
- Loads the architecture and pretrained COCO weights.
- Calls `.eval()`.
- Moves to CUDA if `torch.cuda.is_available()` is true; otherwise stays on CPU (Colab fallback, useful for local smoke tests).
- Returns the unwrapped `nn.Module` — no `DataParallel`, no FP16 conversion, no `torch.compile`. Optimizations are added later by `optim/`.

## `__main__` sanity-check contract

Every `load.py` ends with a `__main__` block that:
1. Calls `load_model()`.
2. Prints `params: X.XM` (total parameter count, in millions, one decimal).
3. Constructs a random tensor of shape `(1, 3, 800, 1200)` on the model's device.
4. Runs a `torch.no_grad()` forward pass.
5. Prints the shapes of the two key outputs (logits / class scores and predicted boxes) — exact key names depend on the model's output dataclass.

The (1, 3, 800, 1200) shape is from the brief. It's a reasonable middle-ground for COCO val (typical 800-shorter-side resize). All HF DETR-family models accept arbitrary `pixel_values` shapes since they don't require fixed-size feature maps; DN-DETR's official code is built the same way.

## Per-model implementation notes

### detr_r50/load.py
- Class: `transformers.DetrForObjectDetection`
- Forward: `model(pixel_values=x)` → `out.logits`, `out.pred_boxes`.

### deformable_detr_r50/load.py
- Class: `transformers.DeformableDetrForObjectDetection`
- Note: HF's port of Deformable DETR uses a pure-PyTorch implementation of the multi-scale deformable attention — no custom CUDA op compile step. Good for portability.
- Forward: same `pixel_values` interface.

### conditional_detr_r50/load.py
- Class: `transformers.ConditionalDetrForObjectDetection`
- Same interface as DETR.

### dab_detr_r50/load.py
- Class: `transformers.DabDetrForObjectDetection` (added in transformers 4.46).
- This is the version-sensitive one — pin `transformers>=4.46.3`.

### dn_detr_r50/load.py
- Adds `vendor/` to `sys.path` at import time.
- Imports `build_dab_deformable_detr` (or the matching factory) from the vendored repo's `models/dn_dab_deformable_detr.py`.
- Loads `checkpoints/checkpoint.pth` via `torch.load(map_location=...)` and `model.load_state_dict(ckpt['model'])`.
- DN-DETR's official forward expects a `NestedTensor` (tensor + mask). The `__main__` block builds a trivial all-ones mask of shape `(1, 800, 1200)` to feed it.
- File budget is tight (under 80 lines) — sys.path hack + checkpoint load + factory call should fit comfortably.

## requirements-detr.txt

Targeting Colab T4 default runtime (Python 3.11, CUDA 12.1):

```
torch==2.4.1
torchvision==0.19.1
transformers==4.46.3
timm==1.0.11
pycocotools==2.0.8
```

DN-DETR's vendor deps (`scipy`, `addict`, `yapf`, `submitit`) are documented in the DN-DETR setup section of the README, not pinned here, since the other four models don't need them.

## DN-DETR setup (lives in models/detr/README.md)

```bash
# from repo root
git submodule add https://github.com/IDEA-Research/DN-DETR.git models/detr/dn_detr_r50/vendor
git submodule update --init --recursive

# DN-DETR vendor extras
pip install scipy addict yapf submitit

# checkpoint (R50, 12 epochs, 44.1 mAP) lives on Google Drive per the official README
mkdir -p models/detr/dn_detr_r50/checkpoints
gdown <FILE_ID> -O models/detr/dn_detr_r50/checkpoints/checkpoint.pth
```

The exact Google Drive `<FILE_ID>` will be looked up from the official README during implementation and pinned in the spec.

## models/detr/README.md outline

1. Purpose (one paragraph): five DETR-family loaders, uniform `load_model()` API.
2. Quick start: `pip install -r requirements-detr.txt`, then `python -m models.detr.detr_r50.load`.
3. Summary table (the one above), with the params/mAP numbers updated to the actual values printed by each `__main__` block once verified.
4. DN-DETR setup subsection (commands above).
5. Pointer to `optim/` and `utils/` as future integration points.

## Repo-level changes outside `models/detr/`

- `README.md`: fix "tpu4 google collab" typo to "T4 GPU (Google Colab)".
- `.gitmodules` (auto-created by `git submodule add`).
- No changes to `utils/`, `optim/`, `infra/`, `results/` — those are not in scope.

## Test plan

For each of the 5 models, on Colab T4:

1. `python -m models.detr.<model>.load`
2. Verify it prints a parameter count within ±5% of the paper number.
3. Verify the forward pass returns logits of shape `(1, num_queries, num_classes_or_+1)` and boxes of shape `(1, num_queries, 4)` without throwing.
4. Verify CUDA memory is non-zero after the forward pass (`torch.cuda.memory_allocated() > 0`).

These are smoke tests, not benchmarks. Real benchmarks come from `utils/loop_bench.py` once that exists.

## Open questions

None blocking. All clarified during brainstorming:
- Utils don't exist yet → `load.py` is self-contained.
- DN-DETR → git submodule + Google Drive checkpoint.
- Hardware → T4 GPU (CUDA), README typo fixed.

## Risks

1. **DAB-DETR HF port maturity.** The HF port was added late and may have subtle weight-loading mismatches. Mitigation: the `__main__` smoke test will catch missing keys / shape mismatches early.
2. **DN-DETR API drift.** The official repo is research code, not maintained as a package. If the factory function name or signature has changed since last commit, `load.py` will need a small adjustment. Mitigation: pin the submodule to a specific commit in the README.
3. **Param-count discrepancies vs. paper.** Backbone variants (DC5, R101) sometimes get conflated with R50. Mitigation: numbers in the table get replaced with the actual `__main__` output before merge.
