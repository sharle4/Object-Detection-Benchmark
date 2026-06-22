"""Nsight Systems (nsys) per-op GPU kernel profiling (notebook 05 nsys section).

Spawns one nsys subprocess per model, queries `nsys stats` for CUDA kernel + memcpy
timings, classifies kernel names into op buckets (Conv / Norm / Activation / ...) and
writes two charts to results/yolox_v7_damo/:
    {model}_nsys_kernel_breakdown.png     -- per-model GPU time by op type
    backbone_device_attribution_nsys.png  -- GPU compute vs GPU memcpy per model
Each per-model PNG is also copied into outputs/jesussebastian/<model>/charts/ and the
global attribution PNG into EVERY model's charts/, so the deliverable zip bundles them.

Best-effort: if nsys is missing it auto-installs; if that fails the whole step is
skipped (the protocol bundle still builds). Run BEFORE run_profiler.py on a fresh
kernel to avoid the CUPTI/torch.profiler conflict.

Run from the Colab project root:
    python utils/notebooks/scripts/run_nsys.py
"""
from __future__ import annotations

import csv as _csv
import glob as _glob
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: save PNGs, never open a window in the subprocess
import matplotlib.pyplot as plt
import numpy as np


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROFILE_MODELS = ["yolox_m", "yolox_l", "yolox_x", "yolov7", "yolov7x", "damo_yolo_m"]
N_WARMUP_NSYS = 20
N_ITERS_NSYS = 50
OWNER = "jesussebastian"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
OUTPUTS_ROOT = PROJECT_ROOT / "outputs" / OWNER

# CUDA kernel name -> op bucket. cuDNN conv kernels carry 'conv'/'winograd'/'scudnn'/
# 'implicit_gemm'/'nchw'/'nhwc'; CUTLASS/cuBLAS GEMMs carry 'gemm'/'tensorop'/'xmma'.
OP_BUCKETS_KERNEL = [
    ("Conv",          re.compile(r"conv|winograd|implicit_gemm|scudnn|cudnn.*(nchw|nhwc)", re.I)),
    ("MatMul/Linear", re.compile(r"\bgemm\b|sgemm|hgemm|tgemm|cutlass|tensorop|xmma", re.I)),
    ("Norm",          re.compile(r"batch_norm|layer_norm|group_norm|instance_norm|bn_", re.I)),
    ("Activation",    re.compile(r"\brelu\b|silu\b|gelu\b|sigmoid\b|tanh\b|hardswish|mish|leaky_relu", re.I)),
    ("Pool",          re.compile(r"pool", re.I)),
    ("Element-wise",  re.compile(r"pointwise|eltwise|vectorized_elementwise|fused_bias|bias_act", re.I)),
    ("Reshape/Index", re.compile(r"\bcopy_\b|permute|contiguous|scatter|gather|strided|transpose", re.I)),
    ("Memcpy",        re.compile(r"memcpy|DtoD|HtoD|DtoH|unified", re.I)),
]
BUCKET_ORDER = ["Conv", "MatMul/Linear", "Norm", "Activation",
                "Pool", "Element-wise", "Reshape/Index", "Memcpy", "Other"]

# Per-model profile script (random input — nsys only needs the kernel shapes).
SCRIPT_TPL = (
    "import sys, torch, importlib\n"
    "sys.path.insert(0, {root!r})\n"
    "try:\n"
    "    load_model = importlib.import_module('models.yolo_x_v7_damo.{model}.load').load_model\n"
    "    model = load_model()\n"
    "    model.eval()\n"
    "    target = model.backbone if hasattr(model, 'backbone') else model\n"
    "    device = next(target.parameters()).device\n"
    "    x = torch.randn(1, 3, 640, 640, device=device)\n"
    "    with torch.inference_mode():\n"
    "        for _ in range({n_warmup}): target(x)\n"
    "        torch.cuda.synchronize()\n"
    "        for _ in range({n_iters}): target(x)\n"
    "        torch.cuda.synchronize()\n"
    "except Exception as exc:\n"
    "    sys.stderr.write('PROFILING ERROR: ' + repr(exc) + '\\n')\n"
    "    sys.exit(1)\n"
)


def _find_nsys():
    candidates = ["/usr/local/cuda/bin/nsys", "/usr/bin/nsys"]
    candidates += _glob.glob("/usr/local/cuda-*/bin/nsys")
    candidates += _glob.glob("/opt/nvidia/nsight-systems-*/bin/nsys")
    for p in candidates:
        if os.path.isfile(p):
            return p
    r = subprocess.run(["which", "nsys"], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def classify_kernel(name: str) -> str:
    for bucket, pat in OP_BUCKETS_KERNEL:
        if pat.search(name):
            return bucket
    return "Other"


def _nsys_stats(nsys_bin: str, nsrep_path: str, report: str):
    # CSV format first; fall back to plain text if --format unsupported.
    for extra in [["--format", "csv"], []]:
        r = subprocess.run(
            [nsys_bin, "stats", "--report", report] + extra + [nsrep_path],
            capture_output=True, text=True,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout
    return ""


def _parse_kern_csv(text: str):
    lines = [l for l in text.splitlines() if l.strip()]
    hdr = next((i for i, l in enumerate(lines)
                if "Name" in l and ("Time" in l or "Instances" in l)), None)
    if hdr is None:
        return []
    rows = []
    for row in _csv.DictReader(lines[hdr:]):
        name = row.get("Name", row.get("name", "")).strip().strip('"')
        raw = (row.get("Total Time (ns)") or row.get("Total Time")
               or row.get("total_time_ns", "0"))
        try:
            total_ns = float(str(raw).replace(",", "").strip().strip('"'))
        except ValueError:
            continue
        raw_c = row.get("Instances", row.get("Count", "1"))
        try:
            calls = int(str(raw_c).replace(",", "").strip().strip('"'))
        except ValueError:
            calls = 1
        if name and total_ns > 0:
            rows.append((name, total_ns, calls))
    return sorted(rows, key=lambda x: -x[1])


def _query_kernels(nsys_bin: str, nsrep_path: str):
    text = _nsys_stats(nsys_bin, nsrep_path, "cuda_gpu_kern_sum")
    if not text:
        print("  nsys stats cuda_gpu_kern_sum returned nothing")
        return []
    rows = _parse_kern_csv(text)
    if not rows:
        print("  could not parse kernel stats; raw output (first 400 chars):")
        print(text[:400])
    return rows


def _query_memcpy_ns(nsys_bin: str, nsrep_path: str) -> float:
    text = _nsys_stats(nsys_bin, nsrep_path, "cuda_gpu_mem_time_sum")
    if not text:
        return 0.0
    lines = [l for l in text.splitlines() if l.strip()]
    hdr = next((i for i, l in enumerate(lines)
                if "Total Time" in l or "Name" in l), None)
    if hdr is None:
        return 0.0
    total = 0.0
    for row in _csv.DictReader(lines[hdr:]):
        raw = (row.get("Total Time (ns)") or row.get("Total Time") or "0")
        try:
            total += float(str(raw).replace(",", "").strip().strip('"'))
        except ValueError:
            pass
    return total


def _resolve_nsys():
    """Locate nsys, auto-installing on Colab if missing. Returns (nsys_bin, models)
    where models is [] when nsys is unavailable (the step then no-ops gracefully)."""
    nsys_bin = _find_nsys()
    if nsys_bin is None:
        print("nsys not found -- installing (takes ~30 s on Colab)...")
        for pkg in ["nsight-systems-2024.1", "nsight-systems-2023.4", "nsight-systems"]:
            ret = subprocess.run(["apt-get", "install", "-y", "-q", pkg], capture_output=True)
            if ret.returncode == 0:
                break
        nsys_bin = _find_nsys()
    if nsys_bin is None:
        print("nsys unavailable -- skipping nsys profiling (best-effort).")
        return sys.executable, []
    r = subprocess.run([nsys_bin, "--version"], capture_output=True, text=True)
    print(f"nsys: {nsys_bin}")
    out = (r.stdout or r.stderr).splitlines()
    if out:
        print(out[0])
    return nsys_bin, PROFILE_MODELS


def _profile_models(nsys_bin: str, models):
    # Lower perf_event_paranoid so nsys can read GPU performance counters.
    subprocess.run(["sudo", "sh", "-c", "echo 0 > /proc/sys/kernel/perf_event_paranoid"],
                   capture_output=True)
    all_op_ms, all_attr_ms = {}, {}
    for mname in models:
        print(f"\n-- {mname} --")
        script_path = Path(tempfile.gettempdir()) / f"nsys_prof_{mname}.py"
        script_path.write_text(SCRIPT_TPL.format(
            root=str(PROJECT_ROOT), model=mname,
            n_warmup=N_WARMUP_NSYS, n_iters=N_ITERS_NSYS,
        ))
        out_prefix = str(Path(tempfile.gettempdir()) / f"nsys_{mname}")
        nsrep = out_prefix + ".nsys-rep"
        cmd = [nsys_bin, "profile", "--trace=cuda", "--sample=none",
               f"--output={out_prefix}", "--force-overwrite=true",
               sys.executable, str(script_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        size = os.path.getsize(nsrep) if os.path.exists(nsrep) else "MISSING"
        print(f"  nsys exit={r.returncode}  rep_size={size}")
        if r.returncode != 0:
            print(f"  nsys FAILED (exit {r.returncode}):\n{r.stderr[-1500:]}")
            continue

        kern_rows = _query_kernels(nsys_bin, nsrep)
        memcpy_ns = _query_memcpy_ns(nsys_bin, nsrep)
        if not kern_rows:
            print("  no kernel rows -- check nsys stderr above")
            continue

        op_ns = defaultdict(float)
        for kname, total_ns, _ in kern_rows:
            op_ns[classify_kernel(kname)] += total_ns
        total_kern_ns = sum(op_ns.values())
        op_ms = {k: v / 1e6 / N_ITERS_NSYS for k, v in op_ns.items()}
        all_op_ms[mname] = op_ms
        gpu_compute_ms = (total_kern_ns - op_ns.get("Memcpy", 0)) / 1e6 / N_ITERS_NSYS
        gpu_memcpy_ms = memcpy_ns / 1e6 / N_ITERS_NSYS
        all_attr_ms[mname] = {"gpu_compute": gpu_compute_ms, "gpu_memcpy": gpu_memcpy_ms}

        print(f"  total GPU kernel : {sum(op_ms.values()):.2f} ms / iter")
        print(f"  GPU memcpy       : {gpu_memcpy_ms:.3f} ms / iter")
        top = sorted(op_ms.items(), key=lambda x: -x[1])[:4]
        print("  top buckets      : " + ", ".join(f"{k}={v:.2f}ms" for k, v in top))
    return all_op_ms, all_attr_ms


def _plot(all_op_ms, all_attr_ms):
    colors = {b: c for b, c in zip(BUCKET_ORDER, plt.cm.tab10.colors)}
    for mname, op_ms in all_op_ms.items():
        present = [(b, op_ms[b]) for b in BUCKET_ORDER if op_ms.get(b, 0) > 0]
        if not present:
            continue
        labels, vals = zip(*present)
        total = sum(vals)
        fig, ax = plt.subplots(figsize=(9, 4))
        bars = ax.bar(labels, vals, color=[colors[l] for l in labels])
        ax.bar_label(bars, [f"{v:.2f}ms\n{100*v/total:.0f}%" for v in vals],
                     fontsize=8, padding=2)
        ax.set_ylabel("Mean GPU kernel time per iter (ms)")
        ax.set_title(f"{mname} -- CUDA kernel breakdown  (nsys, {N_ITERS_NSYS} iters)")
        ax.set_ylim(0, max(vals) * 1.3)
        fig.tight_layout()
        out = RESULTS_DIR / f"{mname}_nsys_kernel_breakdown.png"
        fig.savefig(out, dpi=150)
        # Also drop a copy into the per-model deliverable charts/ dir for the zip.
        charts = OUTPUTS_ROOT / mname / "charts"
        charts.mkdir(parents=True, exist_ok=True)
        fig.savefig(charts / f"{mname}_nsys_kernel_breakdown.png", dpi=150)
        plt.close(fig)
        print(f"saved -> {out}  (+ {charts})")

    if not all_attr_ms:
        return
    models = list(all_attr_ms.keys())
    compute = [all_attr_ms[m]["gpu_compute"] for m in models]
    memcpy = [all_attr_ms[m]["gpu_memcpy"] for m in models]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x, compute, label="GPU kernel compute", color="steelblue")
    b2 = ax.bar(x, memcpy, label="GPU memcpy", color="tomato", bottom=compute)
    ax.bar_label(b1, [f"{v:.2f}ms" for v in compute], label_type="center",
                 fontsize=8, color="white")
    ax.bar_label(b2, [f"{v:.2f}ms" if v > 0.01 else "" for v in memcpy],
                 label_type="center", fontsize=8, color="white")
    ax.set_xticks(x); ax.set_xticklabels(models)
    ax.set_ylabel("Mean model time (ms / iter)")
    ax.set_title(f"Backbone device attribution -- nsys ({N_ITERS_NSYS} iters each)")
    ax.legend()
    fig.tight_layout()
    out = RESULTS_DIR / "backbone_device_attribution_nsys.png"
    fig.savefig(out, dpi=150)
    print(f"saved -> {out}")
    # Cross-model (global) chart: copy the SAME file into every model charts/ dir.
    for m in models:
        cd = OUTPUTS_ROOT / m / "charts"
        cd.mkdir(parents=True, exist_ok=True)
        fig.savefig(cd / "backbone_device_attribution_nsys.png", dpi=150)
    plt.close(fig)
    print(f"copied attribution chart into {len(models)} model charts/ dirs")


def main() -> int:
    print("=" * 72)
    print("RUN NSYS — Nsight Systems per-op GPU kernel profiling")
    print("=" * 72)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    nsys_bin, models = _resolve_nsys()
    if not models:
        print("nsys profiling skipped (no nsys).")
        return 0
    all_op_ms, all_attr_ms = _profile_models(nsys_bin, models)
    _plot(all_op_ms, all_attr_ms)
    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
