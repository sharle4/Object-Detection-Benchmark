"""Dataset utilities for the common DSAI COCO val2017 protocol.

The mandatory protocol is:
- COCO val2017.
- Deterministic subset of 2000 images selected with seed 42.
- Batch size 1.

This module does not require torchvision.  It converts PIL images to torch
float tensors manually so that static validation works even in minimal
containers where torchvision custom ops are unavailable.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

DEFAULT_COCO_IMAGE_ID = 397133
DEFAULT_COCO_FILE_NAME = "000000397133.jpg"
DEFAULT_COCO_URL = f"http://images.cocodataset.org/val2017/{DEFAULT_COCO_FILE_NAME}"
DEFAULT_SUBSET_SIZE = 2000
DEFAULT_SUBSET_SEED = 42


@dataclass(frozen=True)
class CocoImageRecord:
    image_id: int
    file_name: str
    height: int
    width: int


@dataclass
class ImageSample:
    image_id: int
    file_name: str
    image_path: Optional[Path]
    pil_image: Image.Image
    image_tensor: torch.Tensor
    original_size_hw: Tuple[int, int]

    @property
    def images_list(self) -> List[torch.Tensor]:
        return [self.image_tensor]


def pil_to_tensor(pil_image: Image.Image, device: torch.device) -> torch.Tensor:
    """Convert RGB PIL image to float32 CHW tensor in [0, 1]."""
    image = pil_image.convert("RGB")
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor.to(device, non_blocking=True)


def tensor_to_numpy_hwc(image_tensor: torch.Tensor) -> np.ndarray:
    arr = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)


def load_coco_records(annotation_file: os.PathLike[str] | str) -> List[CocoImageRecord]:
    annotation_path = Path(annotation_file)
    if not annotation_path.exists():
        raise FileNotFoundError(f"COCO annotation file not found: {annotation_path}")
    with annotation_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    records: List[CocoImageRecord] = []
    for item in payload.get("images", []):
        records.append(
            CocoImageRecord(
                image_id=int(item["id"]),
                file_name=str(item["file_name"]),
                height=int(item.get("height", 0)),
                width=int(item.get("width", 0)),
            )
        )
    if not records:
        raise ValueError(f"No COCO images found in annotation file: {annotation_path}")
    return sorted(records, key=lambda x: x.image_id)


def select_coco_subset(
    records: Sequence[CocoImageRecord],
    subset_size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SUBSET_SEED,
) -> List[CocoImageRecord]:
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")
    if subset_size > len(records):
        raise ValueError(
            f"subset_size={subset_size} is larger than dataset size={len(records)}"
        )
    rng = random.Random(seed)
    # Match the written protocol: random.sample(..., 2000) with seed 42.
    sampled = rng.sample(list(records), subset_size)
    return sampled


def write_subset_ids(records: Sequence[CocoImageRecord], output_path: os.PathLike[str] | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(f"{rec.image_id}\n")
    return path


def read_subset_ids(path: os.PathLike[str] | str) -> List[int]:
    ids: List[int] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                ids.append(int(stripped))
    return ids


def materialize_coco_subset(
    annotation_file: os.PathLike[str] | str,
    subset_ids_file: os.PathLike[str] | str,
    subset_size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SUBSET_SEED,
) -> List[CocoImageRecord]:
    """Create or load the deterministic subset used by all models."""
    all_records = load_coco_records(annotation_file)
    by_id: Dict[int, CocoImageRecord] = {rec.image_id: rec for rec in all_records}
    subset_path = Path(subset_ids_file)
    if subset_path.exists():
        ids = read_subset_ids(subset_path)
        missing = [x for x in ids if x not in by_id]
        if missing:
            raise ValueError(f"Subset ids not present in annotation file: {missing[:5]}")
        return [by_id[x] for x in ids]
    subset = select_coco_subset(all_records, subset_size=subset_size, seed=seed)
    write_subset_ids(subset, subset_path)
    return subset


def load_image_sample(
    record: CocoImageRecord,
    coco_images_dir: os.PathLike[str] | str,
    device: torch.device,
) -> ImageSample:
    image_path = Path(coco_images_dir) / record.file_name
    if not image_path.exists():
        raise FileNotFoundError(f"COCO image not found: {image_path}")
    pil_image = Image.open(str(image_path)).convert("RGB")
    tensor = pil_to_tensor(pil_image, device)
    return ImageSample(
        image_id=record.image_id,
        file_name=record.file_name,
        image_path=image_path,
        pil_image=pil_image,
        image_tensor=tensor,
        original_size_hw=(pil_image.height, pil_image.width),
    )


def download_single_coco_image(cache_dir: os.PathLike[str] | str = "./data") -> Path:
    """Download the single image used only for smoke tests and fallback demos."""
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / DEFAULT_COCO_FILE_NAME
    if not path.exists():
        urllib.request.urlretrieve(DEFAULT_COCO_URL, str(path))
    return path


def load_single_image_fallback(
    device: torch.device,
    image_path: Optional[os.PathLike[str] | str] = None,
    cache_dir: os.PathLike[str] | str = "./data",
) -> ImageSample:
    """Load one real COCO image for smoke tests.

    This is not compliant with the final protocol by itself.  It is intended for
    quick code checks when the full COCO val2017 directory is not available.
    """
    path = Path(image_path) if image_path is not None else download_single_coco_image(cache_dir)
    pil_image = Image.open(str(path)).convert("RGB")
    tensor = pil_to_tensor(pil_image, device)
    return ImageSample(
        image_id=DEFAULT_COCO_IMAGE_ID,
        file_name=path.name,
        image_path=path,
        pil_image=pil_image,
        image_tensor=tensor,
        original_size_hw=(pil_image.height, pil_image.width),
    )


def make_dry_run_samples(
    n: int,
    device: torch.device,
    height: int = 64,
    width: int = 64,
) -> List[ImageSample]:
    """Create deterministic tiny samples for CI/static smoke tests only."""
    samples: List[ImageSample] = []
    for idx in range(n):
        # A deterministic gradient image, not random noise.  Only used in dry run.
        x = np.linspace(0, 255, width, dtype=np.uint8)
        y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        arr = np.stack(
            [
                np.broadcast_to(x, (height, width)),
                np.broadcast_to(y, (height, width)),
                np.full((height, width), (idx * 37) % 255, dtype=np.uint8),
            ],
            axis=-1,
        )
        pil = Image.fromarray(arr, mode="RGB")
        samples.append(
            ImageSample(
                image_id=900000 + idx,
                file_name=f"dry_run_{idx:06d}.jpg",
                image_path=None,
                pil_image=pil,
                image_tensor=pil_to_tensor(pil, device),
                original_size_hw=(height, width),
            )
        )
    return samples


class CocoSubsetLoader:
    """Lightweight deterministic loader for batch-size-1 benchmarking."""

    def __init__(
        self,
        records: Sequence[CocoImageRecord],
        images_dir: os.PathLike[str] | str,
        device: torch.device,
    ) -> None:
        self.records = list(records)
        self.images_dir = Path(images_dir)
        self.device = device

    def __len__(self) -> int:
        return len(self.records)

    def get(self, index: int) -> ImageSample:
        rec = self.records[index % len(self.records)]
        return load_image_sample(rec, self.images_dir, self.device)

    def iter_first(self, n: int) -> Iterator[ImageSample]:
        for i in range(n):
            yield self.get(i)
