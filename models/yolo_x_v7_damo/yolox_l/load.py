"""Loader for YOLOX-l, COCO-pretrained, from the official Megvii release."""
import torch
from pathlib import Path
from yolox.exp import get_exp

MODEL_ID = "yolox-l"
WEIGHTS_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_l.pth"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "yolox_l.pth"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained YOLOX-l in eval mode, on CUDA if available."""
    exp = get_exp(None, MODEL_ID)
    model = exp.get_model()
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        torch.hub.download_url_to_file(WEIGHTS_URL, str(CHECKPOINT))
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model"])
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
