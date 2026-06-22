"""Loader for DN-DETR R50 from vendored IDEA-Research/DN-DETR + Google Drive checkpoint.

load_model() returns an HF-shaped wrapper: it accepts a pixel_values tensor and
returns SimpleNamespace(logits, pred_boxes), matching the HF DETR-family models.
This lets utils.loop_bench and utils.coco_eval.detr_adapter consume DN-DETR
without any branching.

Import note: this file lives inside *this repo's* top-level ``models`` package
(``models.detr.dn_detr_r50.load``), and the vendored DN-DETR repo *also* has a
top-level package literally named ``models``. A bare ``import models.DN_DAB_DETR``
would resolve to the repo package (already in ``sys.modules['models']``) and
fail. ``_vendor_path()`` stashes the repo's ``models``/``util`` entries, prepends
the vendor dir, performs the vendor imports, then restores -- so the rest of
``run_all_baselines`` still sees the repo packages.
"""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

VENDOR = Path(__file__).parent / "vendor"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "checkpoint.pth"

if not (VENDOR / "models" / "DN_DAB_DETR").is_dir():
    raise ModuleNotFoundError(
        f"DN-DETR vendor submodule missing/empty under {VENDOR}. The repo was "
        f"cloned without submodules. From the repo root run:\n"
        f"    git submodule update --init --depth 1 "
        f"models/detr/dn_detr_r50/vendor"
    )


def _is_conflict(key: str) -> bool:
    return key in ("models", "util") or key.startswith(("models.", "util."))


@contextmanager
def _vendor_path():
    """Make ``models``/``util`` resolve to the vendor for the duration of the block.

    Stash+drop the repo's ``models*``/``util*`` sys.modules entries, prepend
    VENDOR to sys.path, then restore everything on exit (even on error) so the
    rest of the process keeps seeing the repo packages.
    """
    saved = {k: sys.modules[k] for k in list(sys.modules) if _is_conflict(k)}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, str(VENDOR))
    try:
        yield
    finally:
        if str(VENDOR) in sys.path:
            sys.path.remove(str(VENDOR))
        for k in [k for k in list(sys.modules) if _is_conflict(k)]:
            del sys.modules[k]
        sys.modules.update(saved)


with _vendor_path():
    from models.DN_DAB_DETR import build_DABDETR  # noqa: E402
    from util.misc import NestedTensor  # noqa: E402


def _args() -> SimpleNamespace:
    """Args namespace for build_DABDETR; mirrors vendor/main.py parser defaults."""
    return SimpleNamespace(
        dataset_file="coco", device="cuda" if torch.cuda.is_available() else "cpu",
        backbone="resnet50", dilation=False, position_embedding="sine",
        pe_temperatureH=20, pe_temperatureW=20, batch_norm_type="FrozenBatchNorm2d",
        return_interm_layers=False, backbone_freeze_keywords=None, lr_backbone=1e-5,
        hidden_dim=256, dropout=0.0, nheads=8, dim_feedforward=2048,
        enc_layers=6, dec_layers=6, num_queries=300, num_patterns=0,
        transformer_activation="prelu", pre_norm=False, random_refpoints_xy=False,
        aux_loss=True, masks=False, frozen_weights=None, num_select=300,
        focal_alpha=0.25, eos_coef=0.1,
        cls_loss_coef=1, bbox_loss_coef=5, giou_loss_coef=2,
        mask_loss_coef=1, dice_loss_coef=1,
        set_cost_class=2, set_cost_bbox=5, set_cost_giou=2,
        use_dn=False, scalar=5, label_noise_scale=0.2, box_noise_scale=0.4,
        contrastive=False, use_mqs=False, use_lft=False,
    )


class _DnDetrHFShim(nn.Module):
    """Wraps the vendor DN-DETR so callers can pass a pixel_values tensor and get
    SimpleNamespace(logits, pred_boxes), matching the HF DETR-family contract."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, pixel_values: torch.Tensor):
        b, _, h, w = pixel_values.shape
        mask = torch.zeros(b, h, w, dtype=torch.bool, device=pixel_values.device)
        samples = NestedTensor(pixel_values, mask)
        out = self.inner(samples)
        return SimpleNamespace(logits=out["pred_logits"], pred_boxes=out["pred_boxes"])


def load_model() -> torch.nn.Module:
    """Returns DN-DETR R50 wrapped to match the HF DETR-family call/return
    contract, in eval mode, on CUDA if available."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"DN-DETR checkpoint not found at {CHECKPOINT}. Download the official "
            f"DN-DETR-R50 checkpoint (see models/detr/README.md) and place it "
            f"there -- it is gitignored and not fetched automatically."
        )
    # Build inside the vendor-path context so any deferred `from models...` /
    # `import util` inside build_DABDETR also resolve to the vendor.
    with _vendor_path():
        inner, _, _ = build_DABDETR(_args())
        state = torch.load(CHECKPOINT, map_location="cpu")
        inner.load_state_dict(state["model"], strict=False)
    inner.eval()
    model = _DnDetrHFShim(inner)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: DN-DETR R50 (vendored, HF-shim wrapped)")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
