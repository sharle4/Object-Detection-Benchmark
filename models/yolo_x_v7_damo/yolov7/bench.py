"""Bench script for YOLOv7: latency + COCO mAP on the 2000-image seed=42 subset.

The model is loaded with RepConv branches fused (see load.py for why). Latency
uses the index-0 image of the seed=42 2000-image COCO subset (RGB, [0,1]),
the same letterboxed dataset used for mAP. Seeds fixed to 42 throughout.

Invoke from repo root:

    python -m models.yolo_x_v7_damo.yolov7.bench
"""
import json
from pathlib import Path
import torch
from torchvision.ops import nms

from utils.loop_bench import benchmark_inference
from utils.coco_eval import evaluate_map
from models.yolo_x_v7_damo._yolo_coco_dataset import COCO_80_TO_91, get_coco_val_subset_yolo
from models.yolo_x_v7_damo.yolov7.load import MODEL_ID, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
OUT_NAME = "yolov7"


def yolov7_adapter(outputs, image_ids, image_sizes_hw, *,
                   img_size: int = 640, conf_thr: float = 0.001, iou_thr: float = 0.65,
                   max_det: int = 300):
    """YOLOv7 `model(x)` -> (inference: (B, n_anchors, 85), training_outs: list).

    Decoded boxes in `inference` are cxcywh in canvas (640x640) coords. We run
    multi-class NMS with the class-offset trick, de-letterbox to original image
    size, and remap 80-class -> COCO 91-class.

    TODO(P3->P1): hoist into `utils/notebooks/03_coco_eval.ipynb` once the YOLO
    benchmark contract is stable across the family.
    """
    pred = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
    coco_preds = []
    for b, (img_id, (h_orig, w_orig)) in enumerate(zip(image_ids, image_sizes_hw)):
        x = pred[b]
        x = x[x[:, 4] > conf_thr]
        if x.shape[0] == 0:
            continue
        # scores per (anchor, class) = obj_conf * class_conf
        x[:, 5:] *= x[:, 4:5]
        # cxcywh -> xyxy
        cx, cy, w, h = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)
        scores, cls_ids = x[:, 5:].max(dim=1)
        keep_mask = scores > conf_thr
        boxes = boxes[keep_mask]; scores = scores[keep_mask]; cls_ids = cls_ids[keep_mask]
        if boxes.shape[0] == 0:
            continue
        # per-class NMS via offset trick (avoid suppressing across classes)
        max_wh = 7680.0
        boxes_off = boxes + cls_ids.float().unsqueeze(1) * max_wh
        keep = nms(boxes_off, scores, iou_thr)[:max_det]
        boxes = boxes[keep]; scores = scores[keep]; cls_ids = cls_ids[keep]

        r = min(img_size / h_orig, img_size / w_orig)
        new_w_canvas, new_h_canvas = int(round(w_orig * r)), int(round(h_orig * r))
        pad_left = (img_size - new_w_canvas) // 2
        pad_top = (img_size - new_h_canvas) // 2

        for (x1, y1, x2, y2), s, c in zip(boxes.detach().cpu().tolist(), scores.tolist(), cls_ids.tolist()):
            x1 = max(0.0, min((x1 - pad_left) / r, float(w_orig)))
            y1 = max(0.0, min((y1 - pad_top) / r, float(h_orig)))
            x2 = max(0.0, min((x2 - pad_left) / r, float(w_orig)))
            y2 = max(0.0, min((y2 - pad_top) / r, float(h_orig)))
            cls_idx = int(c)
            if not 0 <= cls_idx < 80:
                continue
            coco_preds.append({
                "image_id": int(img_id),
                "category_id": COCO_80_TO_91[cls_idx],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(s),
            })
    return coco_preds


def main() -> dict:
    # Seeds fixed to 42 throughout (protocol).
    import random
    import numpy as np
    random.seed(42); np.random.seed(42)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)

    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())

    # Protocol latency input: a single REAL COCO val2017 image (index 0 of the
    # seed=42 2000-image subset), preprocessed exactly like the mAP path below.
    # (NMS is in the adapter, outside model(x), so latency is content-independent.)
    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640)
    x = ds[0][0].unsqueeze(0).to(device)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)

    mAP = evaluate_map(model, ds, output_adapter=yolov7_adapter)

    result = {
        "model": OUT_NAME,
        "params_M": n_params / 1e6,
        "mAP": mAP["mAP"], "mAP_50": mAP["mAP_50"], "mAP_75": mAP["mAP_75"],
        "mAP_small": mAP["mAP_small"], "mAP_medium": mAP["mAP_medium"], "mAP_large": mAP["mAP_large"],
        "n_predictions": mAP["n_predictions"],
        "latency_mean_ms": lat["mean_ms"], "latency_std_ms": lat["std_ms"],
        "latency_p50_ms": lat["p50"], "latency_p95_ms": lat["p95"], "latency_p99_ms": lat["p99"],
        "fps": lat["fps"], "n_iters": lat["n_iters"], "device": lat["device"],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{OUT_NAME}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"wrote {out_path}")
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
