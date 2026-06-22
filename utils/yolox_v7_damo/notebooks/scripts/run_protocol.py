"""Protocol latency timing + per-model deliverable basics (notebook 05 protocol cell).

For each of the six models this writes the timing-derived deliverables into
outputs/jesussebastian/<model>/:
    results/latencies.csv   -- raw 1000-iter cuda.Event timings
    results/summary.csv     -- mean/std/p50/p95/p99/fps/params (the protocol numbers)
    results/submodules.csv  -- coarse backbone/neck/head CUDA-time split (+ other_untagged)
    config.yaml             -- the exact protocol configuration for this model

The fine-grained op breakdown (backbone_ops/model_ops/system_breakdown/kernels) is
run_profiler.py; the charts are run_charts.py. Kept separate so each is small to read.

Protocol (cross-team comparable): T4, FP32, batch=1, single 640x640 image (index-0 of
the seed=42 2000-image COCO val2017 subset, model-specific preprocessing), 50 warmup +
1000 timed forwards each bracketed by cuda.Event + synchronize, seeds fixed to 42.

Run from the Colab project root:
    python utils/notebooks/scripts/run_protocol.py
"""
from __future__ import annotations

import importlib
import os
import random
import sys
from pathlib import Path


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# compat shim: torch >= 2.4 renamed FunctionEventAvg.self_cuda_time_total ->
# self_device_time_total. Re-expose the old name so the aggregation below works on
# both. (Same shim the original protocol cell installed.)
try:
    from torch.autograd.profiler_util import FunctionEvent as _FE, FunctionEventAvg as _FEA
    for _cls in (_FE, _FEA):
        if not hasattr(_cls, "self_cuda_time_total") and hasattr(_cls, "self_device_time_total"):
            _cls.self_cuda_time_total = property(lambda s: s.self_device_time_total)
        if not hasattr(_cls, "cuda_time_total") and hasattr(_cls, "device_time_total"):
            _cls.cuda_time_total = property(lambda s: s.device_time_total)
except Exception:  # noqa: BLE001
    pass

import numpy as np
import pandas as pd
import torch
from torch.profiler import profile, record_function, ProfilerActivity
from models.yolo_x_v7_damo._yolo_coco_dataset import get_coco_val_subset_yolo

OWNER = "jesussebastian"
PROTOCOL_MODELS = ["yolox_m", "yolox_l", "yolox_x", "damo_yolo_m", "yolov7", "yolov7x"]
N_WARMUP, N_ITERS = 50, 1000
PROFILE_ITERS = 30
GPU_NAME = "NVIDIA Tesla T4"

CHECKPOINTS = {
    "yolox_m":     "Megvii-BaseDetection/YOLOX: yolox_m.pth (0.1.1rc0)",
    "yolox_l":     "Megvii-BaseDetection/YOLOX: yolox_l.pth (0.1.1rc0)",
    "yolox_x":     "Megvii-BaseDetection/YOLOX: yolox_x.pth (0.1.1rc0)",
    "damo_yolo_m": "Cwhgn/DAMO-YOLO-M (HuggingFace): damoyolo_tinynasL35_M.pth",
    "yolov7":      "WongKinYiu/yolov7: yolov7.pt (v0.1)",
    "yolov7x":     "WongKinYiu/yolov7: yolov7x.pt (v0.1)",
}

# Per-model preprocessing for the real COCO latency input (matches bench.py mAP path).
PREPROC = {
    "yolox_m":     dict(channel_order="bgr", scale=1.0),
    "yolox_l":     dict(channel_order="bgr", scale=1.0),
    "yolox_x":     dict(channel_order="bgr", scale=1.0),
    "damo_yolo_m": dict(channel_order="rgb", scale=1.0),
    "yolov7":      dict(channel_order="rgb", scale=1.0 / 255),
    "yolov7x":     dict(channel_order="rgb", scale=1.0 / 255),
}

# aten op -> category, used only to split GPU compute vs memcopy so the submodules.csv
# 'other_untagged' row can exclude the CPU-launch slice (kept identical to run_profiler).
ATEN_CATEGORIES = [
    ("Conv",                       ("convolution",)),
    ("MatMul/Linear",              ("linear", "addmm", "matmul", "bmm", "::mm")),
    ("Attention (SDPA + softmax)", ("scaled_dot_product", "softmax")),
    ("LayerNorm",                  ("layer_norm",)),
    ("BatchNorm",                  ("batch_norm",)),
    ("Activation",                 ("relu", "gelu", "silu", "tanh", "sigmoid")),
    ("Elementwise (add/mul/etc)",  ("add", "mul", "sub", "div", "rsqrt", "sqrt", "pow", "where")),
    ("Reshape/Copy",               ("view", "reshape", "transpose", "permute", "contiguous",
                                    "clone", "copy_", "_to_copy", "expand")),
    ("Reduce",                     ("sum", "mean", "max.", "min.", "argmax", "topk", "amax", "amin")),
]
COPY_PATTERNS = ("copy_", "_to_copy", "contiguous", "clone")


def _classify_aten(name):
    n = name.lower()
    if not n.startswith("aten::"):
        return None
    base = n[len("aten::"):]
    for cat, pats in ATEN_CATEGORIES:
        if any(p in base for p in pats):
            return cat
    return "Other"


def _is_copy(name):
    n = name.lower().replace("aten::", "")
    return any(p in n for p in COPY_PATTERNS)


class _Tagger:
    """Wrap a module forward in a record_function('my::sub::<name>') region."""
    __slots__ = ("name", "ctx")

    def __init__(self, name):
        self.name = name
        self.ctx = None

    def pre(self, _m, _i):
        self.ctx = record_function(self.name)
        self.ctx.__enter__()

    def post(self, _m, _i, _o):
        self.ctx.__exit__(None, None, None)
        self.ctx = None


def _tag_submodules(model):
    """Tag only the coarse backbone/neck/head submodules (my::sub::). Returns handles."""
    handles = []
    for tag in ("backbone", "neck", "head"):
        obj = getattr(model, tag, None)
        if obj is not None:
            t = _Tagger("my::sub::" + tag)
            handles.append(obj.register_forward_pre_hook(t.pre))
            handles.append(obj.register_forward_hook(t.post))
    return handles


def _self_cuda_us(ev):
    return getattr(ev, "self_cuda_time_total",
           getattr(ev, "self_device_time_total",
           getattr(ev, "cuda_time_total",
           getattr(ev, "device_time_total", 0)))) or 0


def run_one(NAME: str) -> None:
    print("\n========== " + NAME + " ==========")
    OUT = PROJECT_ROOT / "outputs" / OWNER / NAME
    (OUT / "results").mkdir(parents=True, exist_ok=True)

    random.seed(42); np.random.seed(42)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)

    load_model = importlib.import_module("models.yolo_x_v7_damo." + NAME + ".load").load_model
    model = load_model(); model.eval()
    device = next(model.parameters()).device
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC[NAME])
    x = ds[0][0].unsqueeze(0).to(device)

    def fwd():
        return model(x)

    # ---- 50 warmup + 1000 timed cuda.Event iters (protocol exact) ----
    print("  warmup {}, timed {} ...".format(N_WARMUP, N_ITERS))
    with torch.inference_mode():
        for _ in range(N_WARMUP):
            fwd()
    torch.cuda.synchronize()

    latencies = np.empty(N_ITERS, dtype=np.float64)
    with torch.inference_mode():
        for i in range(N_ITERS):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record(); fwd(); t1.record()
            torch.cuda.synchronize()
            latencies[i] = t0.elapsed_time(t1)

    summary = {
        "model": NAME, "gpu": GPU_NAME, "batch_size": 1, "precision": "FP32",
        "n_warmup": N_WARMUP, "n_iters": N_ITERS,
        "mean_ms":  float(latencies.mean()),
        "std_ms":   float(latencies.std()),
        "p50_ms":   float(np.percentile(latencies, 50)),
        "p95_ms":   float(np.percentile(latencies, 95)),
        "p99_ms":   float(np.percentile(latencies, 99)),
        "fps":      float(1000.0 / latencies.mean()),
        "params_M": float(n_params),
        "post_processing_included": True,
    }
    print("  mean={:.2f} ms  std={:.2f}  fps={:.2f}".format(
        summary["mean_ms"], summary["std_ms"], summary["fps"]))

    pd.DataFrame({"iter": np.arange(N_ITERS), "latency_ms": latencies}) \
      .to_csv(OUT / "results" / "latencies.csv", index=False)
    pd.DataFrame([summary]).to_csv(OUT / "results" / "summary.csv", index=False)

    # ---- short profiler pass: coarse submodule split + aten compute/memcopy ----
    handles = _tag_submodules(model)
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.inference_mode():
                for _ in range(PROFILE_ITERS):
                    fwd()
            torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    submodule_ms = {}
    compute_us = memcopy_us = 0.0
    for ev in prof.key_averages():
        if ev.key.startswith("my::sub::"):
            submodule_ms[ev.key[len("my::sub::"):]] = _self_cuda_us(ev) / 1e3 / PROFILE_ITERS
            continue
        if _classify_aten(ev.key) is None:
            continue
        cuda_t = _self_cuda_us(ev)
        if cuda_t > 0:
            if _is_copy(ev.key):
                memcopy_us += cuda_t
            else:
                compute_us += cuda_t

    gpu_compute_ms = compute_us / 1e3 / PROFILE_ITERS
    memcopy_ms_val = memcopy_us / 1e3 / PROFILE_ITERS
    cpu_launch_ms = max(0.0, summary["mean_ms"] - gpu_compute_ms - memcopy_ms_val)

    # ---- submodules.csv (backbone/neck/head + other_untagged) ----
    sub_total = sum(submodule_ms.values()) or summary["mean_ms"]
    sub_rows = [{"submodule": k, "mean_ms": v,
                 "pct_of_wall": v / summary["mean_ms"] * 100}
                for k, v in sorted(submodule_ms.items(), key=lambda kv: -kv[1])]
    other = max(0.0, summary["mean_ms"] - sub_total - cpu_launch_ms)
    if other > 0.05:
        sub_rows.append({"submodule": "other_untagged", "mean_ms": other,
                         "pct_of_wall": other / summary["mean_ms"] * 100})
    pd.DataFrame(sub_rows).to_csv(OUT / "results" / "submodules.csv", index=False)
    print("  submodules: " + (", ".join(f"{r['submodule']}={r['mean_ms']:.2f}ms"
                                         for r in sub_rows) or "(none)"))

    # ---- config.yaml ----
    (OUT / "config.yaml").write_text(
        "model: {}\n"
        "checkpoint: {}\n"
        "dataset: COCO val2017\n"
        "dataset_subset: 2000 images, seed=42 reproducible subset\n"
        "gpu: {}\n"
        "batch_size: 1\n"
        "precision: FP32\n"
        "input_size: 640x640\n"
        "warmup_iters: {}\n"
        "timed_iters: {}\n"
        "latency_measure: cuda.Event(enable_timing=True) around model.forward, under torch.inference_mode\n"
        "post_processing_included: true\n"
        "params_M: {:.2f}\n"
        "profiler_iters: {}\n"
        "notes: |\n"
        "  Latencies: raw cuda events, no profiler overhead.\n"
        "  Input: index-0 image of seed=42 2000-image COCO val2017 subset, model-specific preprocessing.\n"
        "  Submodule/backbone-op/system breakdown from a separate {}-iter profiler pass.\n"
        "  post_processing_included=true: YOLO eval() forward includes decode.\n"
        "  YOLOv7/YOLOv7x: flat nn.Sequential -- backbone_ops.csv absent (no submodule split).\n"
        "  Conv2d tagged by kernel size (Conv1x1/Conv3x3/Conv5x5/ConvNxN) and depthwise flag.\n"
        .format(NAME, CHECKPOINTS.get(NAME, "see models/yolo/" + NAME + "/load.py"),
                GPU_NAME, N_WARMUP, N_ITERS, n_params, PROFILE_ITERS, PROFILE_ITERS)
    )


def main() -> int:
    print("=" * 72)
    print("RUN PROTOCOL — latency timing + summary/latencies/submodules/config.yaml")
    print("=" * 72)
    if not torch.cuda.is_available():
        print("no CUDA -- run on a Colab T4 runtime")
        return 1
    for name in PROTOCOL_MODELS:
        try:
            run_one(name)
        except Exception as e:  # noqa: BLE001 — one model failing never aborts the rest
            print("SKIP {}: {}: {}".format(name, type(e).__name__, e))
    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
