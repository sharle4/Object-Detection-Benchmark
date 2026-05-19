# TODO(P3->P1): This wrapper exists because utils/coco_loader.py::get_coco_val_subset
# applies DETR-family preprocessing (shortest-side=800, ImageNet mean/std normalize),
# which is wrong for YOLO inference. YOLOX (and YOLO-family models) expect a square
# 640x640 letterboxed BGR float32 input with values in [0, 255] — no division by 255,
# no ImageNet mean/std. This matches the official YOLOX preproc (yolox/data/data_augment.py).
#
# Once 02_coco_loader.ipynb exports a `get_coco_val_subset_yolo()` variant that does
# letterboxing + BGR + [0,255] float, this wrapper can be deleted and every bench.py
# in models/yolo/* can import from utils.coco_loader instead. Not blocking the MR;
# raise on review.
"""YOLO-flavored COCO val2017 dataset wrapper.

Subclasses `utils.coco_loader.CocoSubsetDataset` so the same seed=42 sample of
2000 image IDs is used as for the DETR family — numbers across the two families
are directly comparable when computed on this subset.
"""
from __future__ import annotations
import numpy as np
import torch
from PIL import Image

from utils.coco_loader import CocoSubsetDataset


# YOLO/COCO 80-class index -> COCO 91-class category_id (the IDs that appear in
# instances_val2017.json). pycocotools matches predictions to ground-truth via
# this 91-class space; emitting 80-class indices directly silently produces
# mAP == 0.0. Canonical table — same as used by torchvision and ultralytics.
COCO_80_TO_91 = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
    43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
    62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
    85, 86, 87, 88, 89, 90,
]


def letterbox(
    pil_img: Image.Image,
    new_size: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[Image.Image, float, int, int]:
    """Resize-and-pad `pil_img` to (new_size, new_size) preserving aspect ratio.

    Returns the canvas, the scale factor `r`, and the (pad_left, pad_top) offsets,
    so the inverse transform can recover original-image coordinates from a
    prediction on the canvas:

        x_orig = (x_canvas - pad_left) / r
        y_orig = (y_canvas - pad_top)  / r
    """
    w, h = pil_img.size
    r = min(new_size / h, new_size / w)
    new_w, new_h = int(round(w * r)), int(round(h * r))
    dw, dh = new_size - new_w, new_size - new_h
    pad_left, pad_top = dw // 2, dh // 2
    resized = pil_img.resize((new_w, new_h))
    canvas = Image.new("RGB", (new_size, new_size), color)
    canvas.paste(resized, (pad_left, pad_top))
    return canvas, r, pad_left, pad_top


class CocoYoloDataset(CocoSubsetDataset):
    """Same 2000-image seed=42 sample as `CocoSubsetDataset`, YOLO-preprocessed.

    `__getitem__(i)` returns `(tensor, target, image_id)` where:
        tensor          : (3, img_size, img_size) float32 in [0, 1]
        target['annotations'] : raw COCO annotation list (unchanged)
        target['orig_size']   : (h_orig, w_orig) ints, original COCO image size
        target['letterbox']   : (scale_r, pad_left, pad_top), for inverse transform
        image_id              : int, COCO image id

    `orig_size` is passed through unchanged so adapters can de-normalize bboxes
    back to the source image coordinate frame (per the evaluate_map contract,
    `image_sizes_hw` is original COCO h/w, not the letterboxed canvas).
    """

    def __init__(self, n_images: int = 2000, seed: int = 42, img_size: int = 640):
        # Parent's shortest_side argument is unused here because we override
        # __getitem__ entirely; we still call super().__init__ to reuse the
        # CocoDetection base and the seeded ID sampling.
        super().__init__(n_images=n_images, seed=seed, shortest_side=img_size)
        self.img_size = img_size

    def __getitem__(self, i: int):
        img_id = self.ids[i]
        pil_img, anns = self.base[self._id_to_pos[img_id]]
        w_orig, h_orig = pil_img.size  # PIL is (W, H)
        canvas, r, pad_left, pad_top = letterbox(pil_img, new_size=self.img_size)
        # YOLOX expects BGR float32 in [0, 255] — match official yolox/data/data_augment.py::preproc.
        arr = np.array(canvas)[:, :, ::-1]  # RGB -> BGR, HWC uint8
        tensor = torch.from_numpy(arr.transpose(2, 0, 1).copy()).float()  # CHW, [0, 255]
        target = {
            "annotations": anns,
            "orig_size": (h_orig, w_orig),
            "letterbox": (r, pad_left, pad_top),
        }
        return tensor, target, img_id


def get_coco_val_subset_yolo(n_images: int = 2000, img_size: int = 640) -> CocoYoloDataset:
    """Convenience constructor mirroring `utils.coco_loader.get_coco_val_subset`."""
    return CocoYoloDataset(n_images=n_images, seed=42, img_size=img_size)
