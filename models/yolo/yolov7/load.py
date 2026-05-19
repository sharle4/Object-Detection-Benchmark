"""Loader for YOLOv7, COCO-pretrained, from the official WongKinYiu release.

RepConv reparameterization note
-------------------------------
YOLOv7 uses RepConv blocks: at training time each block carries multiple parallel
3x3 / 1x1 / identity branches. For inference these branches are mathematically
collapsed into a single 3x3 convolution ("reparameterization") — same outputs,
faster forward, smaller graph. Benchmarking the unfused (training-time) graph
gives misleading latency numbers because it executes branches that would never
run in production.

`model.fuse()` in WongKinYiu/yolov7 iterates over modules and calls
`fuse_repvgg_block()` on every RepConv (in addition to the standard Conv+BN
fusion). We call it explicitly before eval() so the benchmark sees the deploy
graph, not the training graph.
"""
import sys
import torch
from pathlib import Path

MODEL_ID = "yolov7"
WEIGHTS_URL = "https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7.pt"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "yolov7.pt"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained YOLOv7 in eval mode, on CUDA if available.

    The returned module has its RepConv branches collapsed (reparameterized) and
    its Conv+BN pairs fused — i.e. the deploy-time graph.
    """
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        torch.hub.download_url_to_file(WEIGHTS_URL, str(CHECKPOINT))
    # YOLOv7's hubconf.py does `from models.yolo import Model`, which collides with
    # our project's models/yolo/ package already registered in sys.modules.
    # Temporarily evict our models.* entries so hub imports resolve to YOLOv7's own
    # modules inside the hub cache directory.
    # YOLOv7's hub code does `from models.yolo import Model` and
    # `from utils.datasets import letterbox`, both of which collide with our
    # project's models/ and utils/ packages. Evict both namespaces so hub
    # imports resolve to YOLOv7's own modules in the hub cache directory.
    saved_modules = {k: v for k, v in sys.modules.items()
                     if k in ("models", "utils")
                     or k.startswith("models.") or k.startswith("utils.")}
    for k in saved_modules:
        del sys.modules[k]
    try:
        model = torch.hub.load(
            "WongKinYiu/yolov7",
            "custom",
            path_or_model=str(CHECKPOINT),
            autoshape=False,
            trust_repo=True,
        )
    finally:
        sys.modules.update(saved_modules)
    model.fuse()
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {MODEL_ID}")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.no_grad():
        out = model(x)
    if isinstance(out, torch.Tensor):
        print(f"output shape: {tuple(out.shape)}")
    elif isinstance(out, (list, tuple)):
        print(f"output type: {type(out).__name__}, len={len(out)}")
        for i, o in enumerate(out):
            if isinstance(o, torch.Tensor):
                print(f"  [{i}] shape: {tuple(o.shape)}")
            else:
                print(f"  [{i}] type: {type(o).__name__}")
    else:
        print(f"output type: {type(out).__name__}")
