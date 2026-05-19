"""Bench script for DAMO-YOLO-M: latency + COCO mAP on the 2000-image seed=42 subset.

DAMO-YOLO's model returns a (cls_scores, bbox_preds) tuple in eval mode, NOT
the ultralytics (N,6) shape that the shared `yolo_adapter` expects. We use the
vendored `damo.utils.demo_utils.postprocess` to apply NMS, then de-letterbox
to original image coordinates and remap 80-class -> COCO 91-class.

Invoke from repo root:

    python -m models.yolo.damo_yolo_m.bench
"""
import json
import sys
from pathlib import Path
import torch
from torchvision.ops import nms

from utils.loop_bench import benchmark_inference
from utils.coco_eval import evaluate_map
from models.yolo._yolo_coco_dataset import COCO_80_TO_91, get_coco_val_subset_yolo
from models.yolo.damo_yolo_m.load import MODEL_ID, VENDOR, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolo"
OUT_NAME = "damo_yolo_m"


def damo_yolo_adapter(outputs, image_ids, image_sizes_hw, *,
                      img_size: int = 640, conf_thr: float = 0.001, iou_thr: float = 0.65,
                      max_det: int = 300):
    """DAMO-YOLO `model(x)` -> (cls_scores: (B,A,80), bbox_preds: (B,A,4) xyxy in canvas).

    Multi-class NMS with the class-offset trick, de-letterbox to original image
    size, 80-class -> COCO 91-class remap.

    TODO(P3->P1): hoist into `utils/notebooks/03_coco_eval.ipynb` once the YOLO
    benchmark contract is stable across the family. The shared `yolo_adapter`
    cannot handle DAMO-YOLO because its model emits a two-tensor tuple (scores +
    boxes) rather than a per-image (N,6) tensor.
    """
    # Some DAMO-YOLO builds return a list of post-processed BoxList objects
    # rather than the raw (scores, boxes) tuple — handle both.
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))

    if isinstance(outputs, (list, tuple)) and len(outputs) == 2 and isinstance(outputs[0], torch.Tensor):
        cls_scores, bbox_preds = outputs
    elif isinstance(outputs, (list, tuple)) and hasattr(outputs[0], "bbox"):
        # already a list of BoxList; convert directly
        return _adapter_from_boxlist(outputs, image_ids, image_sizes_hw, img_size=img_size)
    else:
        raise RuntimeError(
            f"Unrecognized DAMO-YOLO output type: {type(outputs).__name__}. "
            f"If this is a new DAMO-YOLO release, update damo_yolo_adapter."
        )

    coco_preds = []
    for b, (img_id, (h_orig, w_orig)) in enumerate(zip(image_ids, image_sizes_hw)):
        scores_b = cls_scores[b]  # (A, 81): older GFL head; col 0 is background
        boxes_b = bbox_preds[b]   # (A, 4) xyxy canvas
        if scores_b.shape[-1] == 81:
            scores_b = scores_b[:, 1:]  # drop background → (A, 80), col i = COCO i

        max_scores, cls_ids = scores_b.max(dim=1)
        keep_mask = max_scores > conf_thr
        boxes = boxes_b[keep_mask]
        scores = max_scores[keep_mask]
        cls_ids = cls_ids[keep_mask]
        if boxes.shape[0] == 0:
            continue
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


def _adapter_from_boxlist(outputs, image_ids, image_sizes_hw, *, img_size: int = 640):
    """Fallback path when DAMO returns a list of BoxList (already post-NMS).

    Labels here follow the older 81-channel convention (0=background,
    1..80=COCO classes), so we subtract 1 to get standard 0-indexed COCO.
    """
    coco_preds = []
    for bl, img_id, (h_orig, w_orig) in zip(outputs, image_ids, image_sizes_hw):
        if bl is None or len(bl) == 0:
            continue
        boxes = bl.bbox.detach().cpu().tolist()  # (N, 4) xyxy on canvas
        scores = bl.get_field("scores").detach().cpu().tolist()
        labels = bl.get_field("labels").detach().cpu().tolist()
        r = min(img_size / h_orig, img_size / w_orig)
        new_w_canvas, new_h_canvas = int(round(w_orig * r)), int(round(h_orig * r))
        pad_left = (img_size - new_w_canvas) // 2
        pad_top = (img_size - new_h_canvas) // 2
        for (x1, y1, x2, y2), s, c in zip(boxes, scores, labels):
            x1 = max(0.0, min((x1 - pad_left) / r, float(w_orig)))
            y1 = max(0.0, min((y1 - pad_top) / r, float(h_orig)))
            x2 = max(0.0, min((x2 - pad_left) / r, float(w_orig)))
            y2 = max(0.0, min((y2 - pad_top) / r, float(h_orig)))
            cls_idx = int(c) - 1  # 1-indexed (background=0) → 0-indexed COCO 80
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
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())

    x = torch.randn(1, 3, 640, 640, device=device)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)

    # DAMO-YOLO uses BGR + ImageNet mean/std in [0, 255] scale (see damo/utils/preprocess.py).
    ds = get_coco_val_subset_yolo(
        n_images=2000, img_size=640,
        channel_order="bgr", scale=1.0,
        mean=(123.675, 116.28, 103.53),
        std=(58.395, 57.12, 57.375),
    )
    mAP = evaluate_map(model, ds, output_adapter=damo_yolo_adapter)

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
