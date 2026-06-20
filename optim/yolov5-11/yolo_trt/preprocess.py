"""Preprocessing — letterbox resize written DIRECTLY into pinned host memory.

The runner exposes its pinned input buffer; `letterbox_into()` writes the
normalized CHW tensor straight into it, so the host path is exactly one
write + one async DMA (no intermediate numpy copies, no pageable staging).
True zero-copy (decode + resize on GPU) is a DALI / CV-CUDA integration
point; the hook is `TRTRunner.input_device_ptr` — anything that fills that
device buffer can skip the H2D memcpy entirely.
"""
from __future__ import annotations

import cv2
import numpy as np


def letterbox_chw(image, imgsz: int = 640, color: int = 114):
    """Standard Ultralytics letterbox -> (CHW float32 /255, gain, pad)."""
    img = cv2.imread(str(image)) if isinstance(image, (str, bytes)) or \
        hasattr(image, "__fspath__") else image
    if img is None:
        raise FileNotFoundError(image)
    h0, w0 = img.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = round(h0 * r), round(w0 * r)
    if (nh, nw) != (h0, w0):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas = np.full((imgsz, imgsz, 3), color, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = img
    chw = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return chw[None], r, (left, top)


def letterbox_into(dst: np.ndarray, image, imgsz: int = 640):
    """Letterbox directly into a preallocated (pinned) (1,3,H,W) buffer."""
    chw, r, pad = letterbox_chw(image, imgsz)
    np.copyto(dst, chw)
    return r, pad


def scale_boxes_back(boxes_xyxy: np.ndarray, gain: float, pad, orig_hw):
    """Map letterboxed xyxy boxes back to original image coordinates.
    Operates on <= 300 boxes — negligible host cost, standard COCO step."""
    left, top = pad
    boxes = boxes_xyxy.copy()
    boxes[:, [0, 2]] -= left
    boxes[:, [1, 3]] -= top
    boxes /= gain
    h, w = orig_hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes
