# Project conventions

DSAI 2026 Project 2 — multi-detector object-detection benchmarking on COCO val2017. 6-person team. Hardware target: **Google Colab T4 GPU, batch size 1**. Local Python env has no torch/CUDA — runtime checks happen on Colab, not locally.

Antoine is P5 (DETR family + distillation + shared utils). All work lands on branch `antoine`. Other teammates have their own branches.

## Notebooks own the canonical `.py` modules

`utils/notebooks/00_setup_colab.ipynb`, `01_loop_bench.ipynb`, `02_coco_loader.ipynb`, `03_coco_eval.ipynb` are the source of truth for the team's shared benchmark utilities. Each implementation notebook's `%%writefile` Export cell writes the canonical `utils/loop_bench.py`, `utils/coco_loader.py`, `utils/coco_eval.py`.

- **`utils/loop_bench.py`, `coco_loader.py`, `coco_eval.py` are NOT tracked in git** — they regenerate per Colab session.
- Edit the notebook cell, not the generated `.py`.
- Before any script does `from utils.X import Y`, the corresponding notebook's Export cell must have run at least once in that Colab session.

## Colab path convention

`%%writefile` and `%run -i` use the literal absolute path `/content/project-dsai/utils/X.py`. IPython does **not** expand `$PROJECT_ROOT` in cell-magic arguments — discovered the hard way when the original `$PROJECT_ROOT/utils/loop_bench.py` magic raised `FileNotFoundError` on Colab.

## Dataset preprocessing

`CocoSubsetDataset` returns DETR-style preprocessed tensors: resize so shortest side = 800, ImageNet-normalize. Compatible with HF DETR-family models. **Torchvision detection models (Faster R-CNN, RetinaNet, etc.) do their own preprocessing internally and will mis-score on these tensors** — use a DETR-style smoke test when validating the eval pipeline. (The original Faster R-CNN smoke test in 03 came back with `mAP_50 ≈ 1e-05`; HF DETR R50 + `detr_adapter` is the working choice.)

## Reproducibility

`seed=42` everywhere. `random.Random(42).sample(...)` in `CocoSubsetDataset` so all 6 teammates evaluate on the same image subset.

## Shared Drive folder

```
/content/drive/MyDrive/dsai_coco/
├── val2017/
├── annotations/instances_val2017.json
└── .cache/
```

All teammates point at the same path. ~1.5 GB total; downloaded once per teammate.

## Dependency strategy

`00_setup_colab` pip-installs `transformers==4.46.3 timm==1.0.11 pycocotools==2.0.8 matplotlib pandas` at fixed versions. **Torch/torchvision come from Colab's runtime and are informational-only — no strict version assertion.** Colab ships ahead of any sane pin (e.g., currently 2.10.0+cu128) and fighting it isn't worth it.

## DETR family loaders

`models/detr/{detr_r50, deformable_detr_r50, conditional_detr_r50, dab_detr_r50, dn_detr_r50}/load.py` — each exposes `load_model() -> torch.nn.Module` returning a COCO-pretrained, eval-mode, CUDA-resident model. Four use HuggingFace `transformers`; DN-DETR vendors the official repo as a submodule at `models/detr/dn_detr_r50/vendor/` (pinned to `ff3902a2`). Pinned deps in `models/detr/requirements-detr.txt`.

## Development workflow

For non-trivial features: `superpowers:brainstorming → superpowers:writing-plans → superpowers:subagent-driven-development`. Spec and plan get committed under `docs/superpowers/specs/` and `docs/superpowers/plans/` before implementation starts.

Subagent-driven execution dispatches a fresh implementer per task, then a combined spec+quality reviewer per task, then a final holistic reviewer over the whole branch.

## Local-env caveats

- Python 3.14.3 locally; no torch/transformers/pycocotools installed.
- JSON validity is the local test bar for notebooks; runtime tests live on Colab.
- Don't generate `utils/*.py` from the local machine — those files only get written by Colab's `%%writefile` cells.
