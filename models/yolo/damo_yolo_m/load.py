"""Loader for DAMO-YOLO-M, COCO-pretrained.

DAMO-YOLO has no pip package and no torch.hub entrypoint, so the source repo is
vendored on first run (cloned into ./vendor/, gitignored). Weights are also
downloaded on first run into ./checkpoints/ (gitignored).

Note: the original 0.3.1 release (tinynasL20_M) has been removed from upstream —
both the git tag and the GitHub-hosted weights URL now 404. We use the current
master's tinynasL35_M variant instead, with weights re-hosted on HuggingFace.
"""
import contextlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
import torch


@contextlib.contextmanager
def _chdir(path: Path):
    """DAMO-YOLO configs reference NAS structure files via CWD-relative paths
    (e.g. './damo/base_models/backbones/nas_backbones/tinynas_L35_kxkx.txt'),
    so the config + model build must run with CWD=VENDOR.
    """
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)

MODEL_ID = "damo_yolo_m"
DAMO_REPO_URL = "https://github.com/tinyvision/DAMO-YOLO.git"
VENDOR = Path(__file__).parent / "vendor"
CONFIG_REL = "configs/damoyolo_tinynasL35_M.py"
WEIGHTS_URL = "https://huggingface.co/Cwhgn/DAMO-YOLO-M/resolve/main/damoyolo_tinynasL35_M.pth"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "damoyolo_tinynasL35_M.pth"


def _ensure_vendor() -> None:
    if VENDOR.exists() and (VENDOR / "damo").exists():
        return
    # Clean up a partial/broken clone from a previous attempt (e.g. failed checkout).
    if VENDOR.exists():
        shutil.rmtree(VENDOR)
    VENDOR.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call([
        "git", "clone", "--depth", "1", DAMO_REPO_URL, str(VENDOR),
    ])


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DAMO-YOLO-M in eval mode, on CUDA if available."""
    _ensure_vendor()
    if str(VENDOR) not in sys.path:
        sys.path.insert(0, str(VENDOR))

    from damo.config.base import parse_config  # noqa: E402
    from damo.detectors.detector import build_local_model  # noqa: E402

    device = "cuda" if torch.cuda.is_available() else "cpu"
    with _chdir(VENDOR):
        config = parse_config(str(VENDOR / CONFIG_REL))
        # The Cwhgn/DAMO-YOLO-M checkpoint was trained with the "legacy" GFL
        # head that outputs num_classes+1 channels (last channel = unused
        # legacy slot). Master defaults to legacy=False which gives 80
        # channels and mismatches the 81-channel weights. With legacy=True,
        # gfl_cls outputs 81 channels but forward_eval slices to the first
        # `num_classes` before postprocess — so downstream labels are clean
        # 0..79 COCO indices, no adapter-side fix needed.
        config.model.head["legacy"] = True
        model = build_local_model(config, device=device)

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if not CHECKPOINT.exists():
        torch.hub.download_url_to_file(WEIGHTS_URL, str(CHECKPOINT))
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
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
