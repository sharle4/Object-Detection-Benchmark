from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import onnx
import torch
import torch.nn as nn
from PIL import Image
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor


MODEL_IDS: Dict[str, str] = {
    "r18": "PekingU/rtdetr_r18vd",
    "r50": "PekingU/rtdetr_r50vd",
    "r101": "PekingU/rtdetr_r101vd",
}


class RTDetrOnnxWrapper(nn.Module):
    """Export only the raw RT-DETR forward outputs.

    Post-processing stays outside ONNX so that we can reuse the Hugging Face
    post_process_object_detection function and keep mAP evaluation comparable.
    """

    def __init__(self, model: nn.Module, use_pixel_mask: bool) -> None:
        super().__init__()
        self.model = model
        self.use_pixel_mask = use_pixel_mask

    def forward(self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor | None = None):
        kwargs = {"pixel_values": pixel_values}

        if self.use_pixel_mask and pixel_mask is not None:
            kwargs["pixel_mask"] = pixel_mask

        outputs = self.model(**kwargs)

        # RT-DETR outputs:
        # logits: [batch, num_queries, num_classes]
        # pred_boxes: [batch, num_queries, 4]
        return outputs.logits, outputs.pred_boxes


def export_model(model_key: str, output_path: Path, image_size: int, opset: int) -> None:
    model_id = MODEL_IDS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[export] model={model_id}")
    print(f"[export] output={output_path}")
    print(f"[export] device={device}")

    processor = RTDetrImageProcessor.from_pretrained(model_id)
    model = RTDetrForObjectDetection.from_pretrained(model_id)
    model.eval().to(device)

    dummy_image = Image.new("RGB", (image_size, image_size), color=(127, 127, 127))
    raw_inputs = processor(images=dummy_image, return_tensors="pt")

    tensor_inputs = {
        key: value.to(device)
        for key, value in raw_inputs.items()
        if torch.is_tensor(value)
    }

    input_names: List[str] = list(tensor_inputs.keys())
    input_tuple = tuple(tensor_inputs[name] for name in input_names)

    print("[export] ONNX input names:", input_names)
    for name, value in tensor_inputs.items():
        print(f"[export] {name}: shape={tuple(value.shape)}, dtype={value.dtype}")

    wrapper = RTDetrOnnxWrapper(
        model=model,
        use_pixel_mask=("pixel_mask" in input_names),
    )
    wrapper.eval().to(device)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    export_kwargs = dict(
        model=wrapper,
        args=input_tuple,
        f=str(output_path),
        input_names=input_names,
        output_names=["logits", "pred_boxes"],
        opset_version=opset,
        do_constant_folding=True,
    )

    try:
        print("[export] trying torch.onnx.export with dynamo=True")
        torch.onnx.export(**export_kwargs, dynamo=True)
    except Exception as exc:
        print("[export] dynamo=True failed, retrying with dynamo=False")
        print(f"[export] reason: {exc}")
        torch.onnx.export(**export_kwargs, dynamo=False)

    print("[export] checking ONNX model")
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print("[export] done")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["r18", "r50", "r101"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    export_model(
        model_key=args.model,
        output_path=Path(args.output),
        image_size=args.image_size,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()