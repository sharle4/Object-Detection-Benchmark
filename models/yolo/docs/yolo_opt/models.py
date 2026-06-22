"""
Unified loader for YOLOv5 / v8 / v9 / v10 / v11 + our new YOLO-Opt.

The 5 ultralytics-hosted versions are pinned at the 's' scale for an
apples-to-apples mAP/latency comparison. `yoloopt_s` is our re-parameterised,
NMS-free, INT8-friendly design — see DESIGN.md.
"""
from __future__ import annotations
import torch
from pathlib import Path
from ultralytics import YOLO

# Map config-name -> ultralytics checkpoint id
MODEL_ZOO: dict[str, str] = {
    "yolov5s":  "yolov5su.pt",   # the 'u' variant uses the anchor-free head (apples-to-apples vs v8+)
    "yolov8s":  "yolov8s.pt",
    "yolov9s":  "yolov9s.pt",
    "yolov10s": "yolov10s.pt",
    "yolov11s": "yolo11s.pt",
}

# Names of our in-house models. Not loaded via ultralytics.
NATIVE_MODELS: dict[str, str] = {
    "yoloopt_s": "yoloopt_s",
    "yoloopt_n": "yoloopt_n",
}

ALL_MODELS = list(MODEL_ZOO) + list(NATIVE_MODELS)

CACHE_DIR = Path(__file__).parent / "weights"
CACHE_DIR.mkdir(exist_ok=True)


def load(cfg: str, device: str = "cuda", fused: bool = False
         ) -> tuple[object, torch.nn.Module]:
    """Return (wrapper, underlying nn.Module on `device`).

    For ultralytics models the wrapper is the YOLO() instance (needed by
    benchmark.py for .val()). For YOLO-Opt the wrapper is None — fuse with
    `fused=True` to get the deploy graph (single-branch + no o2m head)."""
    if cfg in MODEL_ZOO:
        weight = CACHE_DIR / MODEL_ZOO[cfg]
        yolo = YOLO(str(weight) if weight.exists() else MODEL_ZOO[cfg])
        return yolo, yolo.model.to(device).eval()

    if cfg in NATIVE_MODELS:
        from yolo_opt import yoloopt_s, yoloopt_n
        model = (yoloopt_s if cfg == "yoloopt_s" else yoloopt_n)(nc=80)
        ckpt = CACHE_DIR / f"{cfg}.pt"
        if ckpt.exists():
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        model = model.to(device).eval()
        if fused:
            model.fuse()
        return None, model

    raise KeyError(f"Unknown config {cfg!r}. Choose from {ALL_MODELS}")


def dummy_input(batch: int = 1, size: int = 640, device: str = "cuda") -> torch.Tensor:
    """COCO-shaped input. 640 is the canonical eval resolution for all 5 versions."""
    return torch.randn(batch, 3, size, size, device=device)


if __name__ == "__main__":
    # Sanity: instantiate each, count params, FLOPs
    import pandas as pd
    from ultralytics.utils.torch_utils import get_flops

    rows = []
    for cfg in ALL_MODELS:
        _, m = load(cfg, device="cpu")
        params = sum(p.numel() for p in m.parameters()) / 1e6
        try:
            flops = get_flops(m, imgsz=640)
        except Exception:
            flops = float("nan")                    # YOLO-Opt: get_flops trips on tuple inputs
        rows.append({"cfg": cfg, "params (M)": round(params, 2), "GFLOPs": round(flops, 2)})
    print(pd.DataFrame(rows).to_markdown(index=False))
