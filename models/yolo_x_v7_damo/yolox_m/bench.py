"""Bench script for YOLOX-m: latency + COCO mAP on the 2000-image seed=42 subset.

Latency: index-0 image of the seed=42 2000-image COCO subset (BGR, [0,255]),
50 warmup + 1000 measured iters, CUDA events. Seeds fixed to 42 throughout.
mAP: 2000-image COCO val2017 subset via models.yolo._yolo_coco_dataset.

Writes results/yolo/yolox_m.json. Invoke from repo root:

    python -m models.yolo.yolox_m.bench
"""
import json
from pathlib import Path
import torch

from utils.loop_bench import benchmark_inference
from utils.coco_eval import evaluate_map
from models.yolo_x_v7_damo._yolo_coco_dataset import COCO_80_TO_91, get_coco_val_subset_yolo
from models.yolo_x_v7_damo.yolox_m.load import MODEL_ID, load_model

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
OUT_NAME = "yolox_m"


def yolox_adapter(outputs, image_ids, image_sizes_hw, *, img_size: int = 640):
    """YOLOX `model(x)` -> Tensor (B, n_anchors, 85). Decode, NMS, de-letterbox, 80->91.

    TODO(P3->P1): localized here because `utils/coco_eval.py::yolo_adapter` expects
    already-NMSed ultralytics-style (N,6) xyxy+conf+cls tensors with COCO 91-class
    indices. YOLOX emits raw decoded boxes in 80-class space. Once the YOLO
    benchmark contract is stable across the family, hoist this into the
    `%%writefile` cell of `utils/notebooks/03_coco_eval.ipynb`.
    """
    from yolox.utils import postprocess  # imported lazily so non-bench imports stay light

    pred = outputs if isinstance(outputs, torch.Tensor) else outputs[0]
    dets_list = postprocess(pred, num_classes=80, conf_thre=0.001, nms_thre=0.65, class_agnostic=False)

    coco_preds = []
    for det, img_id, (h_orig, w_orig) in zip(dets_list, image_ids, image_sizes_hw):
        if det is None or len(det) == 0:
            continue
        r = min(img_size / h_orig, img_size / w_orig)
        new_w, new_h = int(round(w_orig * r)), int(round(h_orig * r))
        pad_left = (img_size - new_w) // 2
        pad_top = (img_size - new_h) // 2
        for x1, y1, x2, y2, obj_conf, cls_conf, cls_pred in det.detach().cpu().tolist():
            x1 = max(0.0, min((x1 - pad_left) / r, float(w_orig)))
            y1 = max(0.0, min((y1 - pad_top) / r, float(h_orig)))
            x2 = max(0.0, min((x2 - pad_left) / r, float(w_orig)))
            y2 = max(0.0, min((y2 - pad_top) / r, float(h_orig)))
            cls_idx = int(cls_pred)
            if not 0 <= cls_idx < 80:
                continue
            coco_preds.append({
                "image_id": int(img_id),
                "category_id": COCO_80_TO_91[cls_idx],
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(obj_conf * cls_conf),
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
    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640,
                                  channel_order="bgr", scale=1.0)
    x = ds[0][0].unsqueeze(0).to(device)
    lat = benchmark_inference(model, x, n_warmup=50, n_iters=1000)

    mAP = evaluate_map(model, ds, output_adapter=yolox_adapter)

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
