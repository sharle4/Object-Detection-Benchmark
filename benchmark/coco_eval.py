"""COCO mAP evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd
import torch

from benchmark.dataset import ImageSample


def run_coco_map_evaluation(
    annotation_file: str,
    samples: Sequence[ImageSample],
    prepare_fn: Callable[[ImageSample], Any],
    run_fn: Callable[[Any], Any],
    output_to_coco_fn: Callable[[Any, ImageSample], List[Dict[str, Any]]],
    output_json_path: str,
    max_images: Optional[int] = None,
) -> Dict[str, float]:
    """Run COCOeval on a fixed set of samples.

    The function intentionally accepts already materialized `ImageSample`s so
    that the exact same subset used for latency/profiling can be used for mAP.
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except Exception as exc:
        raise ImportError("mAP evaluation requires pycocotools. Install with `pip install pycocotools`.") from exc

    rows: List[Dict[str, Any]] = []
    n_eval = min(max_images or len(samples), len(samples))
    img_ids: List[int] = []
    with torch.no_grad():
        for i in range(n_eval):
            sample = samples[i]
            img_ids.append(int(sample.image_id))
            prepared = prepare_fn(sample)
            output = run_fn(prepared)
            rows.extend(output_to_coco_fn(output, sample))
    output_path = Path(output_json_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows), encoding="utf-8")

    coco_gt = COCO(annotation_file)
    if not rows:
        # COCOeval cannot load an empty detection list.  Return zeros and keep
        # the JSON for debugging.
        return {
            "mAP_50_95": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "eval_images": float(n_eval),
        }
    coco_dt = coco_gt.loadRes(str(output_path))
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.params.imgIds = img_ids
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    stats = coco_eval.stats
    return {
        "mAP_50_95": float(stats[0]),
        "AP50": float(stats[1]),
        "AP75": float(stats[2]),
        "AP_small": float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large": float(stats[5]),
        "eval_images": float(n_eval),
    }


def write_map_csv(metrics: Dict[str, float], output_csv_path: str) -> None:
    path = Path(output_csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(path, index=False)
