from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image
from transformers import RTDetrImageProcessor


MODEL_IDS: Dict[str, str] = {
    "r18": "PekingU/rtdetr_r18vd",
    "r50": "PekingU/rtdetr_r50vd",
    "r101": "PekingU/rtdetr_r101vd",
}


def build_session(
    onnx_path: Path,
    cache_dir: Path,
    fp16: bool,
    verbose: bool,
) -> ort.InferenceSession:
    cache_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        ort.set_default_logger_severity(0)

    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    trt_options = {
        "device_id": 0,
        "trt_fp16_enable": bool(fp16),
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(cache_dir / "engines"),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(cache_dir / "timing"),
        "trt_max_workspace_size": 4 * 1024 * 1024 * 1024,
        "trt_builder_optimization_level": 3,
        # Useful debug option: dumps the ONNX subgraphs that TRT receives.
        # Turn this on only when debugging partitioning.
        "trt_dump_subgraphs": False,
    }

    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {"device_id": 0}),
        "CPUExecutionProvider",
    ]

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=providers,
    )

    print("[ort] session providers:", session.get_providers())

    if "TensorrtExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            "TensorRTExecutionProvider is not active. "
            "This run is not an ONNX Runtime + TensorRT experiment."
        )

    return session


def prepare_inputs(
    session: ort.InferenceSession,
    processor: RTDetrImageProcessor,
    image: Image.Image,
) -> Dict[str, np.ndarray]:
    raw = processor(images=image, return_tensors="pt")

    inputs: Dict[str, np.ndarray] = {}
    for ort_input in session.get_inputs():
        name = ort_input.name

        if name not in raw:
            raise KeyError(
                f"ONNX model expects input '{name}', but processor returned {list(raw.keys())}"
            )

        value = raw[name]
        if not torch.is_tensor(value):
            raise TypeError(f"Processor output {name} is not a tensor")

        inputs[name] = np.ascontiguousarray(value.cpu().numpy())

    return inputs


def postprocess_outputs(
    outputs_np,
    processor: RTDetrImageProcessor,
    image: Image.Image,
    device: torch.device,
):
    logits_np, boxes_np = outputs_np

    outputs = SimpleNamespace(
        logits=torch.from_numpy(logits_np).to(device),
        pred_boxes=torch.from_numpy(boxes_np).to(device),
    )

    target_sizes = torch.tensor(
        [[image.height, image.width]],
        device=device,
    )

    return processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=0.001,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["r18", "r50", "r101"], required=True)
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", default="outputs_ort_trt")
    parser.add_argument("--cache-dir", default="outputs_ort_trt/cache")
    parser.add_argument("--warmup-iters", type=int, default=50)
    parser.add_argument("--bench-iters", type=int, default=1000)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--include-postprocess", action="store_true")
    parser.add_argument("--verbose-ort", action="store_true")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    model_id = MODEL_IDS[args.model]
    onnx_path = Path(args.onnx_path)
    output_dir = Path(args.output_dir) / f"rtdetr_ort_trt_{args.model}"
    results_dir = output_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(args.image).convert("RGB")
    processor = RTDetrImageProcessor.from_pretrained(model_id)

    session = build_session(
        onnx_path=onnx_path,
        cache_dir=Path(args.cache_dir) / args.model,
        fp16=args.fp16,
        verbose=args.verbose_ort,
    )

    ort_inputs = prepare_inputs(session, processor, image)

    postprocess_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("[benchmark] first warmup may be slow because TensorRT builds the engine")
    for _ in range(args.warmup_iters):
        outputs_np = session.run(None, ort_inputs)

        if args.include_postprocess:
            _ = postprocess_outputs(
                outputs_np,
                processor=processor,
                image=image,
                device=postprocess_device,
            )
            if postprocess_device.type == "cuda":
                torch.cuda.synchronize()

    rows = []

    for i in range(args.bench_iters):
        t0 = time.perf_counter()

        outputs_np = session.run(None, ort_inputs)

        if args.include_postprocess:
            _ = postprocess_outputs(
                outputs_np,
                processor=processor,
                image=image,
                device=postprocess_device,
            )
            if postprocess_device.type == "cuda":
                torch.cuda.synchronize()

        wall_ms = (time.perf_counter() - t0) * 1000.0

        rows.append(
            {
                "iteration": i,
                "wall_latency_ms": wall_ms,
            }
        )

    lat_df = pd.DataFrame(rows)
    lat_df.to_csv(results_dir / "latencies.csv", index=False)

    lat = lat_df["wall_latency_ms"].to_numpy(dtype=float)

    summary = {
        "model": f"RT-DETR ORT+TRT {args.model}",
        "backend": "ONNX Runtime + TensorRTExecutionProvider",
        "precision": "FP16" if args.fp16 else "FP32",
        "postprocess_included": bool(args.include_postprocess),
        "mean_wall_latency_ms": float(np.mean(lat)),
        "std_wall_latency_ms": float(np.std(lat)),
        "p50_wall_latency_ms": float(np.percentile(lat, 50)),
        "p90_wall_latency_ms": float(np.percentile(lat, 90)),
        "p99_wall_latency_ms": float(np.percentile(lat, 99)),
        "throughput_fps_wall": float(1000.0 / max(np.mean(lat), 1e-9)),
        "onnx_path": str(onnx_path),
        "checkpoint": model_id,
        "providers": ";".join(session.get_providers()),
    }

    pd.DataFrame([summary]).to_csv(results_dir / "summary.csv", index=False)

    print("[benchmark] summary")
    for key, value in summary.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()