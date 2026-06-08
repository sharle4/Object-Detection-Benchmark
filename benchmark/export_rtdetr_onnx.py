"""CLI helper to export RT-DETR R18/R50/R101 to ONNX for ORT TensorRT."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark.ort_trt_runtime import export_rtdetr_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["r18", "r50", "r101"], required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    export_rtdetr_to_onnx(
        model_key=args.model,
        output_path=Path(args.output),
        image_size=args.image_size,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
