"""
COCO Evaluation Module
======================

Handles downloading COCO val2017, subsetting it, and running pycocotools
to calculate mAP for torchvision models.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import random
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import CocoDetection
from torchvision.transforms import functional as TF

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x


# ============================================================================
# Download & Extraction
# ============================================================================

URLS = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}

def _download_with_progress(url: str, dest_path: str) -> None:
    """Download a file with a tqdm progress bar."""
    import requests
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024 # 1 MB
    with open(dest_path, 'wb') as file, tqdm(
            desc=os.path.basename(dest_path),
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            file.write(data)
            if hasattr(bar, 'update'):
                bar.update(len(data))

def ensure_coco(data_dir: str = "./data/coco") -> Tuple[str, str]:
    """Ensure COCO val2017 and annotations are downloaded and extracted.
    
    Returns
    -------
    img_dir : str
        Path to the val2017 images directory.
    ann_file : str
        Path to the instances_val2017.json file.
    """
    base_dir = Path(data_dir)
    img_dir = base_dir / "val2017"
    ann_file = base_dir / "annotations" / "instances_val2017.json"
    
    if img_dir.exists() and ann_file.exists():
        return str(img_dir), str(ann_file)
        
    base_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = base_dir / ".cache"
    cache_dir.mkdir(exist_ok=True)
    
    for fname, url in URLS.items():
        zip_path = cache_dir / fname
        if not zip_path.exists():
            print(f"[coco] Downloading {fname}...")
            _download_with_progress(url, str(zip_path))
            
        # Only extract if the target directory doesn't look completely extracted
        if fname == "val2017.zip" and not img_dir.exists():
            print(f"[coco] Extracting {fname}...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(base_dir)
        elif fname == "annotations_trainval2017.zip" and not ann_file.exists():
            print(f"[coco] Extracting {fname}...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(base_dir)
            
    return str(img_dir), str(ann_file)


# ============================================================================
# Dataset
# ============================================================================

class CocoSubsetDataset(Dataset):
    """A deterministic subset of COCO validation images."""
    def __init__(self, img_dir: str, ann_file: str, n_images: int = 500, seed: int = 42):
        self.base = CocoDetection(img_dir, ann_file)
        all_ids = sorted(self.base.ids)
        rng = random.Random(seed)
        
        # Subsample IDs
        self.ids = sorted(rng.sample(all_ids, min(n_images, len(all_ids))))
        self._id_to_pos = {iid: pos for pos, iid in enumerate(self.base.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, Dict[str, Any], int]:
        img_id = self.ids[i]
        pil_img, target = self.base[self._id_to_pos[img_id]]
        
        # Keep original sizes for evaluation mapping
        w, h = pil_img.size
        tensor = TF.to_tensor(pil_img)
        
        return tensor, {"annotations": target, "orig_size": (h, w)}, img_id


def custom_collate(batch):
    """Collate function to handle variable sized images and targets."""
    images, targets, img_ids = zip(*batch)
    return list(images), list(targets), list(img_ids)


# ============================================================================
# Evaluation Logic
# ============================================================================

def _torchvision_adapter(outputs: List[Dict[str, torch.Tensor]], image_ids: List[int]) -> List[Dict[str, Any]]:
    """Convert torchvision output format to COCO prediction format."""
    coco_preds = []
    for out, img_id in zip(outputs, image_ids):
        boxes = out["boxes"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        
        for (x1, y1, x2, y2), label, score in zip(boxes, labels, scores):
            coco_preds.append({
                "image_id": int(img_id), 
                "category_id": int(label),
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(score),
            })
    return coco_preds


def evaluate_map_torchvision(
    model: torch.nn.Module, 
    n_images: int = 500, 
    device: torch.device = torch.device("cuda")
) -> Dict[str, float]:
    """Run full mAP evaluation on a subset of COCO val2017."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        print("[coco] ERROR: pycocotools not found. Please 'pip install pycocotools'.")
        return {"mAP": 0.0, "mAP_50": 0.0}

    print(f"\n[coco] Preparing dataset (subset of {n_images} images)...")
    img_dir, ann_file = ensure_coco()
    
    # Supress pycocotools loading prints
    with contextlib.redirect_stdout(io.StringIO()):
        dataset = CocoSubsetDataset(img_dir, ann_file, n_images=n_images)
        coco_gt = COCO(ann_file)
        
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=custom_collate)
    
    print("[coco] Running inference over subset...")
    all_preds = []
    
    model.eval()
    with torch.inference_mode():
        for images, targets, image_ids in tqdm(loader, desc="Inference", leave=False):
            images = [img.to(device) for img in images]
            outputs = model(images)
            preds = _torchvision_adapter(outputs, image_ids)
            all_preds.extend(preds)

    if not all_preds:
        print("[coco] WARNING: Model produced no predictions.")
        return {"mAP": 0.0, "mAP_50": 0.0}

    print("[coco] Computing mAP via pycocotools...")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(all_preds, f)
        pred_file = f.name
        
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(pred_file)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.params.imgIds = sorted(dataset.ids)
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
    os.remove(pred_file)
    stats = coco_eval.stats
    
    res = {
        "mAP": float(stats[0]),
        "mAP_50": float(stats[1]),
    }
    print(f"[coco] mAP: {res['mAP']:.3f} | mAP@.5: {res['mAP_50']:.3f}")
    return res
