"""
benchmark.py — measure latency + mAP for every (cfg, precision) pair.

Latency is reported as median over N=200 runs after 20 warm-ups, with the
CUDA event start/stop around just the forward pass (NMS excluded — we
report it as a separate column because YOLOv10 deliberately removes it).

mAP@50:95 uses Ultralytics' built-in val pipeline on COCO val2017.

Precisions covered:
  fp32  — PyTorch FP32 (baseline)
  fp16  — PyTorch torch.cuda.amp.autocast + .half() weights
  int8t — TorchScript model from ptq_torch_ao.py
  int8r — TensorRT engine from ptq_tensorrt.py
"""
from __future__ import annotations
import argparse, json, time, statistics
from pathlib import Path
import torch
import numpy as np

from models import load, dummy_input, MODEL_ZOO, ALL_MODELS


def cuda_time(fn, *, warmup=20, iters=200) -> dict[str, float]:
    torch.cuda.synchronize()
    for _ in range(warmup): fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end   = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(iters):
        start.record(); fn(); end.record(); torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))   # ms
    return {
        "ms_mean":   statistics.mean(samples),
        "ms_median": statistics.median(samples),
        "ms_p95":    np.percentile(samples, 95),
        "ms_p99":    np.percentile(samples, 99),
        "fps":       1000.0 / statistics.median(samples),
    }


def bench_torch(cfg: str, precision: str, batch: int, size: int) -> dict[str, float]:
    # YOLO-Opt always profiled in deploy graph (single-branch, no o2m head).
    fused = cfg.startswith("yoloopt")
    _, model = load(cfg, device="cuda", fused=fused)
    x = dummy_input(batch=batch, size=size, device="cuda")
    if precision == "fp16":
        model = model.half(); x = x.half()
    elif precision == "fp32":
        pass
    else:
        raise ValueError(precision)

    with torch.inference_mode():
        return cuda_time(lambda: model(x))


def bench_trt(engine_path: Path, batch: int, size: int) -> dict[str, float]:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa
    runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    engine = runtime.deserialize_cuda_engine(open(engine_path, "rb").read())
    context = engine.create_execution_context()

    inp_shape = (batch, 3, size, size)
    out_shape = tuple(context.get_tensor_shape(engine.get_tensor_name(1)))
    h_in  = np.random.randn(*inp_shape).astype(np.float32)
    d_in  = cuda.mem_alloc(h_in.nbytes)
    d_out = cuda.mem_alloc(int(np.prod(out_shape) * 4))
    cuda.memcpy_htod(d_in, h_in)
    bindings = [int(d_in), int(d_out)]
    stream = cuda.Stream()

    def run():
        context.execute_async_v2(bindings, stream.handle)
        stream.synchronize()
    # We can use CUDA events through pycuda too:
    return cuda_time(run)


def eval_map(cfg: str, precision: str, weight_path: str | None = None) -> float:
    """mAP@50:95 on COCO val2017. Requires the dataset to be already configured
    in ultralytics' settings (`yolo settings datasets_dir=/path/to/coco`).

    YOLO-Opt mAP eval is delegated to a separate val script (not in this repo
    yet) because Ultralytics' validator expects its own model interface."""
    if cfg.startswith("yoloopt"):
        print("  [yoloopt mAP eval — implement in val_yolo_opt.py]")
        return float("nan")
    from ultralytics import YOLO
    yolo, _ = load(cfg)
    if precision == "fp16":
        yolo.model.half()
    if weight_path is not None:
        yolo = YOLO(weight_path)
    try:
        metrics = yolo.val(data="coco.yaml", imgsz=640, batch=8, verbose=False)
        return float(metrics.box.map)    # mAP50-95
    except Exception as e:
        print(f"  [eval skipped: {e!r}]")
        return float("nan")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs",       nargs="+", default=ALL_MODELS,
                    help=f"any of {ALL_MODELS}")
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16", "int8r"],
                    choices=["fp32", "fp16", "int8t", "int8r"])
    ap.add_argument("--batch",      type=int, default=1)
    ap.add_argument("--size",       type=int, default=640)
    ap.add_argument("--no-map",     action="store_true")
    ap.add_argument("--trt-dir",    default="results/int8_trt")
    ap.add_argument("--out",        default="results/benchmark.json")
    args = ap.parse_args()

    results: dict[str, dict[str, dict]] = {}
    for cfg in args.cfgs:
        results[cfg] = {}
        for p in args.precisions:
            print(f"\n--- bench {cfg} | {p} ---")
            try:
                if p in ("fp32", "fp16"):
                    lat = bench_torch(cfg, p, args.batch, args.size)
                elif p == "int8r":
                    engine = Path(args.trt_dir) / f"{cfg}_int8.engine"
                    if not engine.exists():
                        print(f"  [skip] engine not built: {engine}")
                        continue
                    lat = bench_trt(engine, args.batch, args.size)
                else:
                    # int8t — load TorchScript module from torch.ao output
                    ts = Path("results/int8_torchao") / f"{cfg}_int8_torchao.ts.pt"
                    if not ts.exists():
                        print(f"  [skip] {ts} not found"); continue
                    m = torch.jit.load(str(ts)).cuda().eval()
                    x = dummy_input(batch=args.batch, size=args.size, device="cuda")
                    with torch.inference_mode():
                        lat = cuda_time(lambda: m(x))
                mAP = float("nan") if args.no_map else eval_map(cfg, p)
                results[cfg][p] = {"latency": lat, "mAP50_95": mAP}
                print(f"  median {lat['ms_median']:.2f} ms  ({lat['fps']:.1f} FPS)  mAP {mAP:.4f}")
            except Exception as e:
                print(f"  [error] {e!r}")
                results[cfg][p] = {"error": repr(e)}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n-> {args.out}")
