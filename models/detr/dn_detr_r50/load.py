"""Loader for DN-DETR R50 from vendored IDEA-Research/DN-DETR + Google Drive checkpoint."""
import sys
from pathlib import Path
from types import SimpleNamespace
import torch

VENDOR = Path(__file__).parent / "vendor"
CHECKPOINT = Path(__file__).parent / "checkpoints" / "checkpoint.pth"
sys.path.insert(0, str(VENDOR))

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


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DN-DETR R50 in eval mode, on CUDA if available."""
    model, _, _ = build_DABDETR(_args())
    state = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(state["model"], strict=False)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return model


if __name__ == "__main__":
    model = load_model()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: DN-DETR R50 (vendored)")
    print(f"device: {device}")
    print(f"params: {n_params / 1e6:.1f}M")
    x = torch.randn(1, 3, 800, 1200, device=device)
    mask = torch.zeros(1, 800, 1200, dtype=torch.bool, device=device)
    samples = NestedTensor(x, mask)
    with torch.no_grad():
        out = model(samples)
    keys = list(out.keys()) if isinstance(out, dict) else []
    print(f"output keys: {keys}")
