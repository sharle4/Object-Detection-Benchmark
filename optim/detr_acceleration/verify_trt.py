"""Colab verifier for TensorRT (technique #10, +trt / +trt-int8).

Prints the install verdict (torch_tensorrt + modelopt), benches baseline FP32 vs
+trt (FP16) and, with --int8, +trt-int8 (INT8 backbone + FP16 head) using the
Part 1 protocol on the report-protocol 640x640 input. With --map, reports
deployable mAP@640 (eval images forced to 640x640 — a SEPARATE metric, not
comparable to the team's native ~800px mAP).

Honest when a backend is unavailable: prints the pip line and the ONNX->trtexec
fallback pointer instead of crashing.

Usage on Colab (after utils/*.py Export cells; install torch-tensorrt + modelopt):
    python -m optim.detr_acceleration.verify_trt detr_r50
    python -m optim.detr_acceleration.verify_trt detr_r50 --int8 --map
"""
from __future__ import annotations

import sys

MAP_DROP_TOL = 0.3


def _bench(model, x):
    from utils.loop_bench import benchmark_inference

    return benchmark_inference(model, x, n_warmup=50, n_iters=1000)


def _deployable_map_640(model_name, config, x, size=640):
    """Deployable mAP@640: wrap the engine so any eval image is resized to
    size x size before the forward, then run the team mAP over the subset."""
    import torch
    import torch.nn.functional as F

    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    from optim.detr_acceleration.op_configs import build_config_model

    engine = build_config_model(model_name, config, x)[0]

    class _Resized(torch.nn.Module):
        def __init__(self, eng):
            super().__init__()
            self.eng = eng

        def forward(self, pixel_values, *a, **k):
            if tuple(pixel_values.shape[-2:]) != (size, size):
                pixel_values = F.interpolate(
                    pixel_values, size=(size, size), mode="bilinear", align_corners=False
                )
            return self.eng(pixel_values)

    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(_Resized(engine), ds, output_adapter=detr_adapter)["mAP"]


def verify(model_name: str, run_int8: bool, run_map: bool) -> None:
    from optim.detr_acceleration.op_configs import build_config_model, get_input
    from optim.detr_acceleration.tensorrt_compile import (
        modelopt_available,
        tensorrt_available,
    )

    print(f"\n========== {model_name}  (TensorRT, technique #10) ==========")
    print(f"[deps] torch_tensorrt={tensorrt_available()}  modelopt={modelopt_available()}")
    if not tensorrt_available():
        print("  torch_tensorrt unavailable. Try:")
        print("    pip install torch-tensorrt   (must match the runtime torch)")
        print("  If no wheel exists for this torch, use the ONNX->trtexec fallback.")
        return

    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    base = _bench(build_config_model(model_name, "baseline", x)[0], x)
    print(f"[baseline fp32] p50={base['p50']:.2f}ms fps={base['fps']:.1f}")

    configs = ["+trt"] + (["+trt-int8"] if run_int8 else [])
    for config in configs:
        try:
            bm, _prec, _opt, notes = build_config_model(model_name, config, x)
            lat = _bench(bm, x)
            sp = base["p50"] / lat["p50"]
            print(f"[{config:10s}] p50={lat['p50']:.2f}ms fps={lat['fps']:.1f}  "
                  f"({sp:.3f}x vs baseline)  {notes}")
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{config:10s}] FAILED -> {type(e).__name__}: {e}")

    if run_map:
        print("[mAP] deployable mAP@640 (eval forced to 640x640) - slow...")
        for config in configs:
            try:
                m = _deployable_map_640(model_name, config, x)
                print(f"[mAP@640] {config}: {m:.4f}")
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc()


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - TensorRT needs a GPU; numbers not comparable.")
    run_int8 = "--int8" in argv
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_int8=run_int8, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
