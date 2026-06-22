"""Loader for DETR R50, COCO-pretrained, via HuggingFace transformers."""
import torch
from transformers import DetrForObjectDetection

MODEL_ID = "facebook/detr-resnet-50"


def load_model() -> torch.nn.Module:
    """Returns a COCO-pretrained DETR R50 in eval mode, on CUDA if available."""
    model = DetrForObjectDetection.from_pretrained(MODEL_ID)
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
    x = torch.randn(1, 3, 800, 1200, device=device)
    with torch.no_grad():
        out = model(pixel_values=x)
    print(f"logits: {tuple(out.logits.shape)}")
    print(f"pred_boxes: {tuple(out.pred_boxes.shape)}")
