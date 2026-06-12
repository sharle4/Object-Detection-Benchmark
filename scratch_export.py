import torch
import torchvision
from torchvision.models.detection import fasterrcnn_resnet50_fpn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = fasterrcnn_resnet50_fpn(weights=None, min_size=640, max_size=640).eval().to(device)

class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
    def forward(self, x):
        # x is a single tensor of shape [1, 3, 640, 640]
        # torchvision models take list of tensors
        imgs = [x[0]]
        out = self.m(imgs)
        # out is list of dicts
        return out[0]["boxes"], out[0]["labels"], out[0]["scores"]

w = Wrapper(model).eval()
dummy = torch.rand(1, 3, 640, 640).to(device)

print("Running forward...")
b, l, s = w(dummy)
print("Forward works.", b.shape)

print("Exporting to ONNX...")
torch.onnx.export(
    w, 
    dummy, 
    "test_faster_rcnn.onnx", 
    opset_version=18,
    input_names=["input"],
    output_names=["boxes", "labels", "scores"]
)
print("Export complete.")
