"""
dataset.py — Single-Image Loading and Preprocessing
=====================================================

This module handles loading a single representative image for the closed-loop
micro-benchmark. We use a real COCO val2017 image (not synthetic noise) to
ensure realistic behavior in BatchNorm layers and the Region Proposal Network.

Why not torch.randn()?
    White noise tensors produce uniformly distributed activations that cause
    abnormal behavior in BatchNorm (statistics diverge from training) and the
    RPN (generates unrealistic proposal distributions). A real image ensures
    the model operates within its trained distribution.

References
----------
- COCO Dataset: https://cocodataset.org
- Image ID 397133: A street scene with pedestrians, cars, and traffic signs —
  a representative object detection input with multiple object scales.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from PIL import Image
from torchvision import transforms as T

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# COCO val2017 image ID 397133 — classic street scene with diverse objects.
# This image contains objects at multiple scales (pedestrians, cars, signs),
# making it representative of typical detection workloads.
_DEFAULT_COCO_IMAGE_ID: str = "000000397133"
_DEFAULT_COCO_URL: str = (
    f"http://images.cocodataset.org/val2017/{_DEFAULT_COCO_IMAGE_ID}.jpg"
)
_DEFAULT_CACHE_DIR: str = os.path.join(".", "data")


def load_representative_image(
    image_path: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
    cache_dir: str = _DEFAULT_CACHE_DIR,
) -> Tuple[List[torch.Tensor], Tuple[int, int]]:
    """Load and preprocess a single representative image for benchmarking.

    If no image path is provided, automatically downloads a standard COCO
    val2017 image (ID 397133) and caches it locally.

    The image is converted to a float32 tensor normalized to [0, 1] range,
    which is the expected input format for torchvision detection models.
    The tensor is pre-moved to the target device so that Host-to-Device
    transfer time is NOT included in inference latency measurements.

    Parameters
    ----------
    image_path : str, optional
        Absolute or relative path to a JPEG/PNG image file. If None,
        the default COCO image is downloaded.
    device : torch.device
        Target device (e.g., ``torch.device("cuda")``). The returned
        tensor will already reside on this device.
    cache_dir : str
        Directory to cache the downloaded image. Created if it does not
        exist. Defaults to ``./data``.

    Returns
    -------
    image_tensors : List[torch.Tensor]
        A list containing a single tensor of shape ``[3, H, W]``, with
        values in ``[0, 1]``. Wrapped in a list because torchvision
        detection models expect ``List[Tensor]`` as input.
    original_size : Tuple[int, int]
        Original ``(height, width)`` of the loaded image before any
        resizing, for reference.

    Raises
    ------
    RuntimeError
        If the image cannot be downloaded or loaded.
    FileNotFoundError
        If the specified ``image_path`` does not exist.

    Examples
    --------
    >>> device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    >>> images, orig_size = load_representative_image(device=device)
    >>> print(images[0].shape)  # e.g., torch.Size([3, 480, 640])
    >>> print(images[0].device) # e.g., cuda:0
    """
    # ------------------------------------------------------------------
    # Step 1: Resolve image path — download if necessary
    # ------------------------------------------------------------------
    if image_path is not None:
        resolved_path = Path(image_path)
        if not resolved_path.exists():
            raise FileNotFoundError(
                f"Specified image not found: {resolved_path.resolve()}"
            )
    else:
        # Download the default COCO image if not already cached
        os.makedirs(cache_dir, exist_ok=True)
        resolved_path = Path(cache_dir) / f"{_DEFAULT_COCO_IMAGE_ID}.jpg"

        if not resolved_path.exists():
            print(f"[dataset] Downloading COCO image {_DEFAULT_COCO_IMAGE_ID}...")
            try:
                urllib.request.urlretrieve(_DEFAULT_COCO_URL, str(resolved_path))
                print(f"[dataset] Saved to {resolved_path}")
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to download COCO image from {_DEFAULT_COCO_URL}. "
                    f"Check your internet connection or provide --image-path."
                ) from exc
        else:
            print(f"[dataset] Using cached image: {resolved_path}")

    # ------------------------------------------------------------------
    # Step 2: Load and convert to tensor
    # ------------------------------------------------------------------
    pil_image: Image.Image = Image.open(str(resolved_path)).convert("RGB")
    original_size: Tuple[int, int] = (pil_image.height, pil_image.width)

    # torchvision detection models apply their own internal transforms
    # (resizing, normalization via GeneralizedRCNNTransform). We only need
    # to convert the PIL image to a float [0, 1] tensor.
    to_tensor = T.ToTensor()  # Converts PIL → [C, H, W] float32 in [0, 1]
    image_tensor: torch.Tensor = to_tensor(pil_image)

    # ------------------------------------------------------------------
    # Step 3: Move to device BEFORE benchmarking
    # ------------------------------------------------------------------
    # Pre-moving the tensor to GPU ensures that Host-to-Device (H2D)
    # transfer latency is NOT included in inference timing. This is
    # intentional: we want to measure pure model compute, not I/O.
    image_tensor = image_tensor.to(device)

    print(
        f"[dataset] Image loaded: shape={list(image_tensor.shape)}, "
        f"dtype={image_tensor.dtype}, device={image_tensor.device}, "
        f"original_size={original_size}"
    )

    # torchvision detection models expect List[Tensor], not a batched tensor.
    # Each element is a single image of shape [C, H, W].
    return [image_tensor], original_size


def get_image_info() -> str:
    """Return a human-readable description of the default benchmark image.

    Returns
    -------
    str
        Description string for documentation/logging purposes.
    """
    return (
        f"COCO val2017 Image ID: {_DEFAULT_COCO_IMAGE_ID}\n"
        f"URL: {_DEFAULT_COCO_URL}\n"
        f"Description: Urban street scene with pedestrians, vehicles, and "
        f"traffic infrastructure. Contains objects at multiple scales, "
        f"representative of typical object detection workloads."
    )
