# YOLO-Family Loaders

Six COCO-pretrained YOLO-family detectors, each exposing a uniform `load_model()` function and a `__main__` smoke check. Inference only — training is out of scope for this directory.

## Quick start

```bash
pip install -r models/detr/requirements-detr.txt   # shared base
pip install -r models/yolo/requirements-yolo.txt   # YOLO extras
python -m models.yolo.yolox_m.load                 # or any other model below
```

## Models

| Model | Paper | Params (paper) | mAP COCO val2017 (paper) | Weights |
|---|---|---|---|---|
| YOLOX-m | [arXiv:2107.08430](https://arxiv.org/abs/2107.08430) | 25M | 46.9 | [Megvii release `yolox_m.pth`](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth) |
| YOLOX-l | [arXiv:2107.08430](https://arxiv.org/abs/2107.08430) | 54M | 49.7 | [Megvii release `yolox_l.pth`](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth) |
| YOLOX-x | [arXiv:2107.08430](https://arxiv.org/abs/2107.08430) | 99M | 51.1 | [Megvii release `yolox_x.pth`](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_x.pth) |
| YOLOv7 | [arXiv:2207.02696](https://arxiv.org/abs/2207.02696) | 37M | 51.4 | [WongKinYiu release `yolov7.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt) |
| YOLOv7-X | [arXiv:2207.02696](https://arxiv.org/abs/2207.02696) | 71M | 53.1 | [WongKinYiu release `yolov7x.pt`](https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7x.pt) |
| DAMO-YOLO-M | [arXiv:2211.15444](https://arxiv.org/abs/2211.15444) | 28M | 49.2 | [Alibaba release `damoyolo_tinynasL20_M.pth`](https://github.com/tinyvision/DAMO-YOLO/releases/download/0.3.1/damoyolo_tinynasL20_M.pth) |

Param and mAP figures are as reported in each paper at input resolution 640×640. Actual param counts are printed by each `load.py`'s `__main__` block. Benchmark mAP is measured by the team's `utils/coco_eval.py` harness via per-family adapters local to each `bench.py` (see "YOLO output formats" below).

## API contract

Every `load.py` exposes:

```python
def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained model in eval mode, on CUDA if available."""
```

The `__main__` block prints the model id, device, parameter count (in millions), and the shape(s) of the forward-pass output on a random `(1, 3, 640, 640)` tensor. YOLO models use 640×640 — the DETR-family convention of 800×1200 does not apply.

Weights are downloaded on first call into a per-model `checkpoints/` subfolder (gitignored). DAMO-YOLO additionally clones the upstream repo into a per-model `vendor/` subfolder (also gitignored) on first call, pinned to commit `1f8feb0` (release 0.3.1).

## YOLOv7 RepConv note

YOLOv7 uses RepConv blocks: at training time each block carries multiple parallel 3×3 / 1×1 / identity branches. For inference these are mathematically collapsed into a single 3×3 convolution ("reparameterization") — same outputs, faster forward pass, smaller graph. Benchmarking the *unfused* (training-time) graph gives misleadingly slow latency numbers because branches that would never execute in production are still being run.

`models/yolo/yolov7/load.py` and `models/yolo/yolov7x/load.py` call `model.fuse()` before `model.eval()`. In the WongKinYiu/yolov7 implementation, `.fuse()` iterates modules and calls `fuse_repvgg_block()` on every `RepConv` (in addition to standard Conv+BN fusion), so a single call covers both the reparameterization and the BN fusion. The benchmark therefore sees the deploy-time graph, not the training-time graph.

## YOLO output formats

The three families return different raw output shapes from `model(x)`:

| Family | `model(x)` output | Class index space |
|---|---|---|
| YOLOX | `(B, n_anchors, 85)` = `cx,cy,w,h,obj_conf, 80*cls_conf` | COCO 80-class |
| YOLOv7 | `(inference: (B, n_anchors, 85), training_outs: list[...])` in eval mode | COCO 80-class |
| DAMO-YOLO | tuple of `(scores, bboxes)` feature-pyramid heads | COCO 80-class |

None of these match the shared `yolo_adapter` in `utils/coco_eval.py`, whose docstring states it expects already-NMSed ultralytics-style `(N, 6) = xyxy+conf+cls` tensors with COCO 91-class indices. Each `bench.py` therefore defines a local adapter (`yolox_adapter`, `yolov7_adapter`, `damo_yolo_adapter`) that:

1. Applies the family's native postprocess (decode boxes, apply NMS, threshold).
2. Maps the 80-class index to COCO's 91-class index (using the canonical 80→91 remap table).
3. Rescales boxes from 640×640 back to the original image size (passed through unchanged by `_yolo_coco_dataset.CocoYoloDataset`).
4. Emits the `[{image_id, category_id, bbox: [x,y,w,h], score}, ...]` list expected by `evaluate_map`.

A `TODO(P3→P1)` is left in each adapter docstring noting that `03_coco_eval.ipynb` should eventually export a generalized YOLO-family adapter so these local copies can be deleted.

## Dataset wrapper

`utils/coco_loader.py::get_coco_val_subset` resizes images to a 800-shortest-side and applies ImageNet normalization — correct for DETR-family models, wrong for YOLO. `models/yolo/_yolo_coco_dataset.py::CocoYoloDataset` is a thin wrapper around the same 2000-image seed=42 subset that:

- letterbox-resizes each image to 640×640 (preserves aspect ratio, pads with 114 grey)
- normalizes to `[0, 1]` by dividing by 255 (no mean/std subtraction)
- exposes the original `(h, w)` so adapters can de-normalize bboxes back to source coordinates

It also exposes `letterbox_info` (scale + pad) on each sample so adapters can correctly reverse the letterbox transform.

## Hardware target

NVIDIA T4 GPU on Google Colab (CUDA 12.1). Loaders fall back to CPU when CUDA is unavailable, which is useful for local smoke checks but produces slow forward passes — for real benchmarks always use the T4 runtime. `benchmark_inference` in `utils/loop_bench.py` asserts CUDA explicitly.

## Integration points

- `load_model()` returns an unwrapped `torch.nn.Module`. Quantization, compilation, and other inference optimizations live in `optim/`, not here.
- COCO data loading and shared mAP evaluation live in `utils/`, owned by another teammate; the YOLO-specific dataset wrapper lives in `models/yolo/_yolo_coco_dataset.py` because the canonical loader does DETR preprocessing.
- Each loader is independent — adding a seventh YOLO model means a new sibling directory under `models/yolo/` following the same `load.py` shape; no central registry to update.
- Bench results are written to `results/yolo/` (gitignored except for `.gitkeep`). `models/yolo/run_all_baselines.py` aggregates per-model JSONs into `baseline_yolo_family.csv`.
