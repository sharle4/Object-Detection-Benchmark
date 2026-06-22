"""torch.profiler op-level breakdown (notebook 05 protocol cell, profiler part).

For each model this runs a short torch.profiler pass with fine-grained leaf-op tags and
writes the profiling-derived deliverables into outputs/jesussebastian/<model>/:
    results/backbone_ops.csv   -- YOLOX/DAMO: backbone-scoped per-op CUDA self-time
    results/model_ops.csv      -- YOLOv7/v7x (flat nn.Sequential): GLOBAL per-op breakdown
    results/system_breakdown.csv -- gpu_compute / mem_copies / cpu_launch / wall
    results/kernels.csv        -- top-5 CUDA kernels (nsys stats) or aten ops (fallback)
    traces/<model>_trace.json  -- chrome://tracing trace

The wall latency comes from results/summary.csv (written by run_protocol.py); if that is
missing it falls back to a short in-script timing. The op taxonomy is imported from
optim.yolox_v7_damo.shared.stage_profiler.leaf_op_label so it matches the optimization breakdown
exactly (no re-implementation). Charts are run_charts.py; coarse submodules.csv is
run_protocol.py.

Run from the Colab project root:
    python utils/notebooks/scripts/run_profiler.py
"""
from __future__ import annotations

import importlib
import os
import random
import re
import shutil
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

# compat shim: torch >= 2.4 renamed self_cuda_time_total -> self_device_time_total.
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
# Reuse the EXACT op taxonomy the optimization breakdown uses (mirror of the protocol
# cell's _leaf_op_label) — imported directly, never re-implemented (shared/__init__ frozen).
from optim.yolox_v7_damo.shared.stage_profiler import leaf_op_label

OWNER = "jesussebastian"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
PROTOCOL_MODELS = ["yolox_m", "yolox_l", "yolox_x", "damo_yolo_m", "yolov7", "yolov7x"]
N_WARMUP, N_ITERS = 50, 1000   # only used by the summary.csv-missing fallback timing
PROFILE_ITERS = 30
GPU_NAME = "NVIDIA Tesla T4"

PREPROC = {
    "yolox_m":     dict(channel_order="bgr", scale=1.0),
    "yolox_l":     dict(channel_order="bgr", scale=1.0),
    "yolox_x":     dict(channel_order="bgr", scale=1.0),
    "damo_yolo_m": dict(channel_order="rgb", scale=1.0),
    "yolov7":      dict(channel_order="rgb", scale=1.0 / 255),
    "yolov7x":     dict(channel_order="rgb", scale=1.0 / 255),
}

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


def _tag_leaf_ops(model):
    """Tag fine-grained leaf ops (my::bb::<op>). Models with a named .backbone (YOLOX,
    DAMO) tag only backbone leaves; flat models (YOLOv7/v7x, no .backbone) tag every leaf
    of the whole model -> model_ops.csv. Returns (handles, used_global_fallback)."""
    handles = []
    bb = getattr(model, "backbone", None)
    used_global_fallback = bb is None
    leaf_root = model if used_global_fallback else bb
    for _, m in leaf_root.named_modules():
        lbl = leaf_op_label(m)
        if lbl is not None:
            t = _Tagger("my::bb::" + lbl)
            handles.append(m.register_forward_pre_hook(t.pre))
            handles.append(m.register_forward_hook(t.post))
    return handles, used_global_fallback


def _self_cuda_us(ev):
    return getattr(ev, "self_cuda_time_total",
           getattr(ev, "self_device_time_total", 0)) or 0


def _parse_nsys_kernels(stats_txt: Path):
    if not stats_txt.exists():
        return []
    text = stats_txt.read_text(errors="ignore")
    m = re.search(r"CUDA (?:GPU )?Kernel (?:Summary|Statistics).*?\n([\s\S]+?)(?:\n\n|\Z)",
                  text, re.IGNORECASE)
    if not m:
        return []
    rows = []
    for line in m.group(1).splitlines():
        cols = re.split(r"\s{2,}", line.strip())
        if len(cols) < 4:
            continue
        try:
            total_ns = int(cols[1].replace(",", ""))
            calls = int(cols[2].replace(",", ""))
            name = cols[-1].strip()
            if not name or name.lower() == "name":
                continue
            rows.append({"kernel": name, "total_ms": total_ns / 1e6, "calls": calls})
        except (ValueError, IndexError):
            continue
    rows.sort(key=lambda r: -r["total_ms"])
    return rows


def _read_mean_ms(OUT: Path, model, x) -> float:
    """Wall mean_ms from results/summary.csv (run_protocol output); if absent, a short
    in-script cuda.Event timing as a fallback so system_breakdown.csv still has a wall."""
    summ = OUT / "results" / "summary.csv"
    if summ.exists():
        try:
            return float(pd.read_csv(summ)["mean_ms"].iloc[0])
        except Exception:  # noqa: BLE001
            pass
    print("  summary.csv missing -- timing a quick fallback wall (run run_protocol.py first)")
    with torch.inference_mode():
        for _ in range(N_WARMUP):
            model(x)
    torch.cuda.synchronize()
    lat = np.empty(N_ITERS, dtype=np.float64)
    with torch.inference_mode():
        for i in range(N_ITERS):
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record(); model(x); t1.record()
            torch.cuda.synchronize()
            lat[i] = t0.elapsed_time(t1)
    return float(lat.mean())


def run_one(NAME: str) -> None:
    print("\n========== " + NAME + " ==========")
    OUT = PROJECT_ROOT / "outputs" / OWNER / NAME
    for sub in ("results", "traces", "nvidia_profiles"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    random.seed(42); np.random.seed(42)
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)

    load_model = importlib.import_module("models.yolo_x_v7_damo." + NAME + ".load").load_model
    model = load_model(); model.eval()
    device = next(model.parameters()).device
    ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC[NAME])
    x = ds[0][0].unsqueeze(0).to(device)

    def fwd():
        return model(x)

    mean_ms = _read_mean_ms(OUT, model, x)

    # ---- tag leaf ops + profile ----
    handles, used_global_fallback = _tag_leaf_ops(model)
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                     record_shapes=True, with_flops=True) as prof:
            with torch.inference_mode():
                for _ in range(PROFILE_ITERS):
                    fwd()
            torch.cuda.synchronize()
    finally:
        for h in handles:
            h.remove()

    prof.export_chrome_trace(str(OUT / "traces" / (NAME + "_trace.json")))

    backbone_op_ms = {}
    compute_us = memcopy_us = 0.0
    aten_rows = []
    for ev in prof.key_averages():
        if ev.key.startswith("my::bb::"):
            backbone_op_ms[ev.key[len("my::bb::"):]] = _self_cuda_us(ev) / 1e3 / PROFILE_ITERS
            continue
        if ev.key.startswith("my::sub::"):
            continue
        if _classify_aten(ev.key) is None:
            continue
        cuda_t = _self_cuda_us(ev)
        if cuda_t > 0:
            if _is_copy(ev.key):
                memcopy_us += cuda_t
            else:
                compute_us += cuda_t
            aten_rows.append({"kernel": ev.key, "total_ms": cuda_t / 1e3 / PROFILE_ITERS,
                              "calls": ev.count / PROFILE_ITERS})

    gpu_compute_ms = compute_us / 1e3 / PROFILE_ITERS
    memcopy_ms_val = memcopy_us / 1e3 / PROFILE_ITERS
    cpu_launch_ms = max(0.0, mean_ms - gpu_compute_ms - memcopy_ms_val)

    # ---- backbone_ops.csv / model_ops.csv ----
    bb_total = sum(backbone_op_ms.values())
    ops_csv_name = "model_ops.csv" if used_global_fallback else "backbone_ops.csv"
    pct_col = "pct_of_model" if used_global_fallback else "pct_of_backbone"
    if bb_total > 0:
        pd.DataFrame([{"op_type": k, "mean_ms": v,
                       pct_col: v / bb_total * 100,
                       "pct_of_wall": v / mean_ms * 100}
                      for k, v in sorted(backbone_op_ms.items(), key=lambda kv: -kv[1])]) \
          .to_csv(OUT / "results" / ops_csv_name, index=False)
        print(f"  {ops_csv_name}: {len(backbone_op_ms)} op types, total {bb_total:.2f} ms")

    # ---- system_breakdown.csv ----
    pd.DataFrame([
        {"component": "gpu_compute_kernels", "ms": gpu_compute_ms,
         "pct_of_wall": gpu_compute_ms / mean_ms * 100,
         "source": "torch.profiler self_cuda_time_total (non-copy ops)"},
        {"component": "memory_copies_d2d", "ms": memcopy_ms_val,
         "pct_of_wall": memcopy_ms_val / mean_ms * 100,
         "source": "torch.profiler self_cuda_time_total (copy_/contiguous/clone/_to_copy)"},
        {"component": "cpu_python_and_launch", "ms": cpu_launch_ms,
         "pct_of_wall": cpu_launch_ms / mean_ms * 100,
         "source": "wall (cuda.Event) - gpu_compute - mem_copies"},
        {"component": "wall_clock_total", "ms": mean_ms, "pct_of_wall": 100.0,
         "source": "summary.csv mean over {} cuda.Event timings".format(N_ITERS)},
    ]).to_csv(OUT / "results" / "system_breakdown.csv", index=False)

    # ---- kernels.csv: real nsys kernel names if present, else aten fallback ----
    nsys_stats = RESULTS_DIR / "nsight" / (NAME + "_stats.txt")
    parsed = _parse_nsys_kernels(nsys_stats)
    if parsed:
        pd.DataFrame(parsed[:5]).assign(source="nsys_stats.txt") \
          .to_csv(OUT / "results" / "kernels.csv", index=False)
        print("  kernels.csv: top-5 from " + nsys_stats.name)
    else:
        aten_rows.sort(key=lambda r: -r["total_ms"])
        pd.DataFrame(aten_rows[:5]).assign(
            source="torch.profiler aten (run run_nsys.py for real kernel names)") \
          .to_csv(OUT / "results" / "kernels.csv", index=False)
        print("  kernels.csv: top-5 aten (no Nsight stats at {})".format(nsys_stats))

    # ---- symlink Nsight outputs into nvidia_profiles/ (if a run_nsys pass saved them) ----
    nsys_rep = RESULTS_DIR / "nsight" / (NAME + ".nsys-rep")
    for src, dst_name in [(nsys_rep, "nsys_benchmark.nsys-rep"), (nsys_stats, "nsys_stats.txt")]:
        if src.exists():
            dst = OUT / "nvidia_profiles" / dst_name
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy(src, dst)


def main() -> int:
    print("=" * 72)
    print("RUN PROFILER — torch.profiler op breakdown (backbone_ops/system/kernels/trace)")
    print("=" * 72)
    if not torch.cuda.is_available():
        print("no CUDA -- run on a Colab T4 runtime")
        return 1
    for name in PROTOCOL_MODELS:
        try:
            run_one(name)
        except Exception as e:  # noqa: BLE001
            print("SKIP {}: {}: {}".format(name, type(e).__name__, e))
    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
