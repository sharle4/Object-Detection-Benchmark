"""validate_accuracy() — COCO mAP50:95 on the locked 2000-image subset,
fed entirely by the TensorRT engine (in-engine NMS; only the <=300-box
coordinate un-letterboxing happens on host, as in every COCO pipeline).

Also implements the precision guard: if FP16 mAP drops more than
MAP_TOLERANCE below the FP32 reference, the caller can rebuild with
FP16_FALLBACK_PATTERNS forcing sensitive layers back to FP32.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import config as C
from .preprocess import letterbox_into, scale_boxes_back
from .trt_runtime import TRTRunner

COCO80_TO_COCO91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]


def _subset(image_list_txt, ann_json):
    from pycocotools.coco import COCO
    coco_gt = COCO(ann_json)
    name_to_id = {im["file_name"]: im["id"]
                  for im in coco_gt.dataset["images"]}
    paths = [p.strip() for p in
             Path(image_list_txt).read_text().splitlines() if p.strip()]
    return coco_gt, paths, [name_to_id[Path(p).name] for p in paths]


def _decode_outputs(out: dict, e2e: bool):
    """Normalize engine outputs to (boxes_xyxy, scores, classes)."""
    if e2e:                                   # v10: output0 = (1, 300, 6)
        det = next(iter(out.values())) if "output0" not in out else out["output0"]
        det = det[0]
        keep = det[:, 4] > 0
        d = det[keep]
        return d[:, :4], d[:, 4], d[:, 5].astype(int)
    n = int(out["num_dets"][0, 0])
    return (out["det_boxes"][0, :n],
            out["det_scores"][0, :n],
            out["det_classes"][0, :n].astype(int))


def validate_accuracy(engine_path, e2e: bool = False,
                      image_list_txt=None, ann_json=None,
                      save_predictions: bool = True) -> float:
    from pycocotools.cocoeval import COCOeval

    image_list_txt = image_list_txt or C.SUBSET_LIST_TXT
    ann_json = ann_json or C.COCO_VAL_ANN
    coco_gt, paths, img_ids = _subset(image_list_txt, ann_json)

    runner = TRTRunner(engine_path, use_cuda_graph=True)
    detections = []
    try:
        for i, (p, img_id) in enumerate(zip(paths, img_ids)):
            img = cv2.imread(p)
            gain, pad = letterbox_into(runner.input_host, img, C.IMG_SIZE)
            runner.run_inference_async()
            runner.synchronize()
            out = {b.name: b.host for b in runner.outputs}
            boxes, scores, cls = _decode_outputs(out, e2e)
            if len(boxes):
                boxes = scale_boxes_back(boxes, gain, pad, img.shape[:2])
                wh = boxes[:, 2:4] - boxes[:, 0:2]
                for (x1, y1), (w, h), sc, c in zip(
                        boxes[:, :2], wh, scores, cls):
                    detections.append(dict(
                        image_id=int(img_id),
                        category_id=int(COCO80_TO_COCO91[int(c)]),
                        bbox=[float(x1), float(y1), float(w), float(h)],
                        score=float(sc)))
            if (i + 1) % 250 == 0:
                print(f"    mAP progress: {i + 1}/{len(paths)}")
    finally:
        runner.close()

    if save_predictions:
        out_json = C.RESULTS_DIR / f"predictions_{Path(engine_path).stem}.json"
        out_json.write_text(json.dumps(detections))
    if not detections:
        return 0.0

    coco_dt = coco_gt.loadRes(detections)
    ev = COCOeval(coco_gt, coco_dt, iouType="bbox")
    ev.params.imgIds = img_ids
    ev.evaluate(); ev.accumulate(); ev.summarize()
    return float(ev.stats[0])


def map_within_tolerance(map_ref: float, map_opt: float,
                         tol: float = C.MAP_TOLERANCE) -> bool:
    """True if optimized mAP is within the allowed degradation budget."""
    return (map_ref - map_opt) <= tol
