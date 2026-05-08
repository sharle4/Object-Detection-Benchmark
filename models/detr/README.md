# DETR-Family Loaders

Five COCO-pretrained DETR-family detectors, each exposing a uniform `load_model()` function and a `__main__` smoke check. Inference only — training is out of scope for this directory.

## Quick start

```bash
pip install -r models/detr/requirements-detr.txt
python -m models.detr.detr_r50.load   # or any other model below
```

## Models

| Model | Paper | Params (paper) | mAP COCO val2017 (paper) | Weights |
|---|---|---|---|---|
| DETR R50 | [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | 41M | 42.0 | HF Hub: `facebook/detr-resnet-50` |
| Deformable DETR R50 | [arXiv:2010.04159](https://arxiv.org/abs/2010.04159) | 40M | 43.8 | HF Hub: `SenseTime/deformable-detr` |
| Conditional DETR R50 | [arXiv:2108.06152](https://arxiv.org/abs/2108.06152) | 44M | 43.0 | HF Hub: `microsoft/conditional-detr-resnet-50` |
| DAB-DETR R50 | [arXiv:2201.12329](https://arxiv.org/abs/2201.12329) | 44M | 42.2 | HF Hub: `IDEA-Research/dab-detr-resnet-50` |
| DN-DETR R50 | [arXiv:2203.01305](https://arxiv.org/abs/2203.01305) | 48M | 44.1 | Official repo (submodule) + Google Drive checkpoint |

Param and mAP figures are as reported in each paper's R50 12-epoch baseline. Run each loader's `__main__` block on Colab T4 to record the actual measured param counts; benchmark mAP will be measured against COCO val2017 by the team's `utils/coco_eval.py` harness once that lands.

## API contract

Every `load.py` exposes:

```python
def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained model in eval mode, on CUDA if available."""
```

The `__main__` block prints the model id, device, parameter count (in millions), and the shapes of `logits` / `pred_boxes` (or, for DN-DETR, the output dict's keys) after a forward pass on a random `(1, 3, 800, 1200)` tensor.

## DN-DETR setup

DN-DETR has no HuggingFace port. The official repo is vendored as a git submodule pinned to commit `ff3902a20d521ead052d1243ff249b19bc1ce531`, and the COCO-pretrained R50 12-epoch checkpoint (44.1 mAP) must be downloaded from Google Drive.

```bash
# from repo root, after a fresh clone
git submodule update --init --recursive

# vendor extras (not in requirements-detr.txt because only DN-DETR needs them)
pip install scipy addict yapf submitit gdown

# checkpoint — find FILE_ID in models/detr/dn_detr_r50/vendor/README.md
# ("Model Zoo" section, R50, 12 epochs, 44.1 mAP row)
mkdir -p models/detr/dn_detr_r50/checkpoints
gdown <FILE_ID> -O models/detr/dn_detr_r50/checkpoints/checkpoint.pth
```

The `checkpoints/` directory is gitignored.

## Hardware target

NVIDIA T4 GPU on Google Colab (CUDA 12.1). Loaders fall back to CPU when CUDA is unavailable, which is useful for local smoke checks but produces slow forward passes — for real benchmarks always use the T4 runtime.

## Integration points

- `load_model()` returns an unwrapped `torch.nn.Module`. Quantization, compilation, and other inference optimizations live in `optim/`, not here.
- COCO data loading and mAP evaluation live in `utils/`, owned by another teammate.
- Each loader is independent — adding a sixth model means a new sibling directory under `models/detr/` following the same `load.py` shape; no central registry to update.
