"""
modal_profile.py
---------------------
Compile each of the 3 detection models with its best optimization variant
(from run 20260616_122931) and profile it with TWO tools in isolated Modal
containers (one container per (model, profiler) pair):

  - torch.profiler  : detailed CPU+CUDA trace, operations table, per-module
                      breakdown, TensorBoard export. CRITICAL: the profiler
                      object lives at the TOP LEVEL of the Modal function
                      body (no nested function), so tensorboard_trace_handler
                      can write the .pt.trace.json file before the container
                      shuts down.
  - Nsight Systems  : low-level system trace (kernels, memory transfers,
                      NVTX ranges, GPU metrics). Launched via subprocess so
                      that `nsys profile` wraps the Python invocation.

Best variants per model (taken from outputs/20260616_122931/results.csv):
    retinanet_r50    : compile_fp16    (x2.29, AP 0.3774)
    fcos_r50         : compile_fp16    (x2.13, AP 0.3336)
    efficientdet_d4  : torchscript_fp16(x3.57, AP 0.4480)

Commands
--------
    # Validate the Nsight installation in the image (cheap)
    modal run models/onestage/modal_profile.py::test_nsys

    # Run torch.profiler + Nsight on all 3 models (6 containers in parallel)
    modal run --detach modal_profile.py

    # Subset
    modal run models/onestage/modal_profile.py --models retinanet_r50
    modal run models/onestage/modal_profile.py --profilers torch    # only torch.profiler
    modal run models/onestage/modal_profile.py --profilers nsight   # only nsys

Fetch
-----
    modal volume get dsai2026 profile/<run_id> ./outputs/

Outputs (under /data/profile/<run_id>/)
---------------------------------------
    torch_<model>/
        tensorboard/<host>_<pid>.<ts>.pt.trace.json   <- drag onto ui.perfetto.dev
        summary_cuda.txt        torch.profiler table sorted by cuda_time_total
        summary_by_shape.txt    same, grouped by input shape
        summary_by_module.txt   same, grouped by stack
        ops_table.csv           profile_tables() DataFrame (CSV)
        modules_table.csv       ModuleBenchmark per-leaf-module timing
        bench.json              mean_ms, std_ms, fps
        run.log                 container stdout/stderr

    nsight_<model>/
        <model>.nsys-rep        open in Nsight Systems GUI
        kern_sum.csv            nsys stats: GPU kernel summary
        gpu_trace.csv           nsys stats: full GPU trace
        nvtx_sum.csv            nsys stats: NVTX range summary
        cuda_api_sum.csv        nsys stats: CUDA API summary
        run.log                 nsys + python output
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import modal


# ============================================================================
# Configuration
# ============================================================================

APP_NAME      = "dsai2026-profile-best"
VOLUME_NAME   = "dsai2026"
PROJECT_ROOT  = "/workspace/project"

# Data (already on the volume after the main run)
COCO_DIR      = "/data/coco"
IMG_DIR       = f"{COCO_DIR}/val2017"
ANN_FILE      = f"{COCO_DIR}/annotations/instances_val2017.json"

# Shared caches
TORCH_CACHE   = "/data/cache/torch"
HF_CACHE      = "/data/cache/hf"

# Best variant per model (from outputs/20260616_122931/results.csv)
BEST_VARIANTS = {
    "retinanet_r50":   ("models.onestage.retinanet_r50",   "torchvision", "compile_fp16"),
    "fcos_r50":        ("models.onestage.fcos_r50",        "torchvision", "compile_fp16"),
    "efficientdet_d4": ("models.onestage.efficientdet_d4", "effdet",      "torchscript_fp16"),
}

# Profiling parameters (smaller than the main bench: profiling traces are
# 100x bigger per iteration than a plain timing pass, so we cap at 100 iter)
N_PROFILE_DATA  = 250    # COCO images loaded
N_PROFILER_WARM = 20     # warmup outside the profile window
N_PROFILER_ACT  = 100    # active iterations recorded


# ============================================================================
# Image: validated PyPI stack + Nsight Systems CLI
# ============================================================================
#
# We start from the same vanilla Debian + Python 3.13 + PyPI stack as
# modal_runner.py (proven to work end-to-end with torch 2.8/cu128 +
# torch_tensorrt 2.8 + tensorrt 10.12). We add Nsight Systems on top of it
# via the official NVIDIA CUDA repository.

image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("wget", "gnupg2", "ca-certificates")
    # Nsight Systems via the official NVIDIA cuda-keyring repo (Debian 12).
    # The repo ships per-version packages (e.g. `nsight-systems-2024.7.2`),
    # not a single `nsight-systems-cli`. We detect the highest version and
    # install it. If `nsight-systems-<ver>` is missing, we fall back to the
    # `nsight-systems-cli-<ver>` (headless) variant.
    .run_commands(
        "wget -q -O /tmp/cuda-keyring.deb "
        "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb",
        "dpkg -i /tmp/cuda-keyring.deb",
        "apt-get update",
        # Debug: show what nsight* packages the apt cache knows about.
        "apt-cache search '^nsight' | sort | head -40",
        # Try a known-stable 2024 nsight-systems-cli first; if it is missing
        # (NVIDIA periodically prunes old packages from the repo) fall back to
        # the highest available version.
        r"""bash -c 'set -e; for v in 2024.7.2 2024.6.2 2024.5.1 2024.4.2 2024.4.1; do PKG="nsight-systems-cli-$v"; if apt-cache show "$PKG" >/dev/null 2>&1; then echo "Installing pinned: $PKG"; apt-get install -y --no-install-recommends "$PKG" && break; fi; done; if ! command -v nsys >/dev/null; then PKG=$(apt-cache search "^nsight-systems-cli-[0-9]" | sort -V | tail -1 | awk "{print \$1}"); if [ -z "$PKG" ]; then PKG=$(apt-cache search "^nsight-systems-[0-9]" | sort -V | tail -1 | awk "{print \$1}"); fi; if [ -z "$PKG" ]; then echo "no nsight-systems package found"; exit 1; fi; echo "Installing fallback: $PKG"; apt-get install -y --no-install-recommends "$PKG"; fi'""",
        "rm /tmp/cuda-keyring.deb",
        "which nsys && nsys --version",
    )
    .pip_install(
        # PyTorch CUDA bundled
        "torch", "torchvision",
        # TensorRT stack
        "tensorrt", "torch-tensorrt",
        # Detection
        "effdet", "timm",
        # Data / eval
        "pycocotools", "opencv-python-headless", "pillow",
        # Utilities
        "pandas", "numpy", "psutil", "tqdm",
        # Profiling
        "tensorboard", "nvtx",
        # ONNX
        "onnx", "onnxruntime-gpu", "onnxsim",
    )
    .add_local_dir(
        ".",
        remote_path=PROJECT_ROOT,
        ignore=[
            ".git", ".venv", "venv", "env", "__pycache__",
            "results", "outputs", "datasets",
            "*.ipynb_checkpoints", "*.nsys-rep",
            ".vscode", ".idea", "node_modules", "local_results", "local_run",
        ],
    )
)

app    = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Tee stdout/stderr to a file on the volume (same helper as modal_runner.py)
# ============================================================================

class _Tee:
    def __init__(self, *streams):
        self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s)
    def flush(self):
        for st in self.streams: st.flush()
    def isatty(self):
        return False


@contextmanager
def _tee_to(log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "w", encoding="utf-8", buffering=1)
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _Tee(orig_out, fh)
    sys.stderr = _Tee(orig_err, fh)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = orig_out, orig_err
        fh.close()


# ============================================================================
# Build the optimized model from its variant name. Re-uses the existing
# VariantSpec catalog so the optimization is byte-identical to the run.
# ============================================================================

def _build_optimized(model_name: str, variant_name: str, profile_data):
    """Load the model and apply the named variant. Returns (model, mod_spec)."""
    import importlib
    from optim.onestage.runner import FULL_VARIANTS, DEFAULT_VARIANTS, RunConfig
    from optim.onestage import ModelSpec, detect

    if model_name not in BEST_VARIANTS:
        raise ValueError(f"Unknown model: {model_name}")
    mod_path, family, _ = BEST_VARIANTS[model_name]
    mod = importlib.import_module(mod_path)

    all_variants = {v.name: v for v in (*DEFAULT_VARIANTS, *FULL_VARIANTS)}
    spec = all_variants.get(variant_name)
    if spec is None:
        raise ValueError(f"Unknown variant: {variant_name}")

    mspec = ModelSpec(model_name, mod, family, has_map=True)

    # Lightweight context object expected by the variant builders (which read
    # ctx.profile_data and ctx.config).
    class _Ctx: pass
    ctx = _Ctx()
    ctx.profile_data = profile_data
    caps = detect()
    ctx.config = RunConfig(
        device="cuda",
        compile_backend=caps.compile_backend,
        trt_available=caps.flags["tensorrt"],
        do_int8=False,
    )

    import torch
    model = mod.load_model("cuda")
    model.eval()
    optimized = spec.build(model, mspec, ctx)
    return optimized, mod, family


# ============================================================================
# torch.profiler job  (1 container per model)
# ============================================================================
#
# Critical correctness note (per the user's instructions):
#
#   The torch.profiler context manager and the iteration loop that calls
#   `prof.step()` MUST run at the TOP LEVEL of the Modal function body.
#   The `tensorboard_trace_handler` is a callback fired by `prof.__exit__`
#   when the active phase completes -- it writes the .pt.trace.json file
#   relative to the current process. If `prof` is created inside a nested
#   helper, the file may be written, garbage-collected, or the process may
#   shut down before the handler has flushed, depending on the Python /
#   torch version. Keeping everything inline guarantees the export.

@app.function(
    image=image,
    gpu="T4",
    cpu=8.0,
    memory=16 * 1024,
    volumes={"/data": volume},
    timeout=3600,
)
def profile_torch(model_name: str, run_id: str):
    """Profile the best variant of `model_name` with torch.profiler.

    The profiler context manager lives at the top of this function.
    """
    import os, sys, json
    from pathlib import Path

    sys.path.insert(0, PROJECT_ROOT)
    os.chdir(PROJECT_ROOT)
    Path(TORCH_CACHE).mkdir(parents=True, exist_ok=True)
    Path(HF_CACHE).mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE
    os.environ["HF_HOME"]    = HF_CACHE
    os.environ["HUGGINGFACE_HUB_CACHE"] = HF_CACHE

    out_dir = Path(f"/data/profile/{run_id}/torch_{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = out_dir / "tensorboard"
    tb_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"

    with _tee_to(log_path):
        _, _, variant_name = BEST_VARIANTS[model_name]
        print(f"[torch.profiler] model={model_name}  variant={variant_name}  run_id={run_id}")

        import torch
        from torch.profiler import (
            profile, ProfilerActivity, schedule, tensorboard_trace_handler,
            record_function,
        )

        # --- Load data and build optimized model -------------------------------
        from utils.onestage.data_loader import load_profiling_data
        data = load_profiling_data(IMG_DIR, ANN_FILE, n=N_PROFILE_DATA)
        print(f"  data        : {len(data)} images")

        optimized, mod, family = _build_optimized(model_name, variant_name, data)
        print(f"  model built : {type(optimized).__name__}")

        # --- Warm up OUTSIDE the profiler --------------------------------------
        # The first compiled forward triggers codegen / JIT / autotune. Letting
        # that bleed into the recorded window would dwarf the measurements.
        print(f"  warmup      : {N_PROFILER_WARM} iterations (outside profile)")
        with torch.no_grad():
            for s in data[:N_PROFILER_WARM]:
                optimized(mod.collate([mod.preprocess(s)], "cuda"))
        torch.cuda.synchronize()

        # --- Profile  (TOP LEVEL, not in a helper) -----------------------------
        # schedule: wait=0, warmup=5 (collected but discarded), active=N_PROFILER_ACT,
        # repeat=1. The trace_handler fires at the end of the active phase.
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=5, active=N_PROFILER_ACT, repeat=1),
            on_trace_ready=tensorboard_trace_handler(
                str(tb_dir),
                worker_name=f"{model_name}_{variant_name}",
            ),
            record_shapes=True,
            profile_memory=True,
            with_stack=True,
            with_flops=True,
            with_modules=True,
        )

        print(f"  profile     : {N_PROFILER_ACT} active iterations")
        prof.__enter__()
        try:
            with torch.no_grad():
                # We need warmup(5) + active(N_PROFILER_ACT) steps in the schedule
                n_total = 5 + N_PROFILER_ACT
                for i, s in enumerate(data[N_PROFILER_WARM : N_PROFILER_WARM + n_total]):
                    inp = mod.preprocess(s)
                    gpu = mod.collate([inp], "cuda")
                    with record_function("model_forward"):
                        optimized(gpu)
                    del inp, gpu
                    prof.step()
            torch.cuda.synchronize()
        finally:
            # __exit__ triggers tensorboard_trace_handler. This MUST run on the
            # main thread, at the root of the function, before we touch the
            # filesystem any further.
            prof.__exit__(None, None, None)

        # --- Sanity check: trace file actually landed on disk ------------------
        trace_files = list(tb_dir.glob("*.pt.trace.json"))
        if trace_files:
            sizes = [p.stat().st_size for p in trace_files]
            print(f"  trace OK    : {len(trace_files)} file(s), "
                  f"total {sum(sizes)/1e6:.1f} MB")
            for p in trace_files:
                print(f"    {p.name}  ({p.stat().st_size/1e6:.1f} MB)")
        else:
            print("  trace WARN  : no .pt.trace.json file was written")

        # --- Save text summaries (op tables) -----------------------------------
        (out_dir / "summary_cuda.txt").write_text(
            prof.key_averages().table(sort_by="cuda_time_total", row_limit=60),
            encoding="utf-8")
        (out_dir / "summary_by_shape.txt").write_text(
            prof.key_averages(group_by_input_shape=True)
                .table(sort_by="cuda_time_total", row_limit=60),
            encoding="utf-8")
        (out_dir / "summary_by_module.txt").write_text(
            prof.key_averages(group_by_stack_n=5)
                .table(sort_by="cuda_time_total", row_limit=60),
            encoding="utf-8")
        print(f"  summaries   : 3 .txt files saved")

        # --- CSV operations table (re-use the existing helper) ----------------
        from utils.onestage.pytorch_profiler import profile_tables
        df = profile_tables(prof)
        df.to_csv(out_dir / "ops_table.csv", index=False)
        print(f"  ops_table   : {len(df)} rows saved")

        # --- Per-leaf-module timing (ModuleBenchmark, CUDA Events) ------------
        # This is the bar-chart-per-module the advisor (mail 3) asks for.
        from utils.onestage.benchmark import ModuleBenchmark, benchmark_model
        mb = ModuleBenchmark()
        bench = benchmark_model(
            optimized, data, mod.preprocess, mod.collate,
            n_warmup=20, n_measure=200, device="cuda",
            module_benchmark=mb,
        )
        modules_df = bench.pop("modules", None)
        if modules_df is not None and not modules_df.empty:
            modules_df.to_csv(out_dir / "modules_table.csv", index=False)
            print(f"  modules     : {len(modules_df)} leaf modules profiled")
        (out_dir / "bench.json").write_text(
            json.dumps({k: float(v) if hasattr(v, "item") else v for k, v in bench.items()},
                       indent=2),
            encoding="utf-8")
        print(f"  bench       : mean_ms={bench['mean_ms']:.2f}  "
              f"std_ms={bench['std_ms']:.2f}  fps={bench['fps']:.1f}")

        try:
            volume.commit()
        except Exception as e:
            print(f"  WARN: volume.commit failed: {e}")

        return {
            "model": model_name, "variant": variant_name, "profiler": "torch",
            "mean_ms": bench["mean_ms"], "fps": bench["fps"],
            "trace_files": [str(p) for p in trace_files],
            "out_dir": str(out_dir),
        }


# ============================================================================
# Nsight Systems job  (1 container per model)
# ============================================================================
#
# Strategy: nsys must wrap the Python process. We launch the existing
# `profiler.nsight_profiler` standalone CLI via subprocess, with nsys taking
# care of the capture window through `--capture-range=cudaProfilerApi` (the
# standalone script calls cudaProfilerStart/Stop around the active phase).
#
# After the recording, we extract aggregated tables via `nsys stats` -- much
# easier to compare across runs than the binary .nsys-rep alone.

@app.function(
    image=image,
    gpu="T4",
    cpu=8.0,
    memory=16 * 1024,
    volumes={"/data": volume},
    timeout=3600,
)
def profile_nsight(model_name: str, run_id: str):
    """Profile the best variant of `model_name` with Nsight Systems."""
    import os, sys, subprocess
    from pathlib import Path

    sys.path.insert(0, PROJECT_ROOT)
    os.chdir(PROJECT_ROOT)
    Path(TORCH_CACHE).mkdir(parents=True, exist_ok=True)
    Path(HF_CACHE).mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = TORCH_CACHE
    os.environ["HF_HOME"]    = HF_CACHE
    os.environ["HUGGINGFACE_HUB_CACHE"] = HF_CACHE

    out_dir = Path(f"/data/profile/{run_id}/nsight_{model_name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    rep_base = out_dir / model_name           # nsys appends .nsys-rep

    with _tee_to(log_path):
        _, _, variant_name = BEST_VARIANTS[model_name]
        print(f"[nsight] model={model_name}  variant={variant_name}  run_id={run_id}")

        # Sanity check the install (fails loudly if nsys is missing).
        r = subprocess.run(["nsys", "--version"], capture_output=True, text=True)
        print(f"  nsys version: {r.stdout.strip() or r.stderr.strip()}")

        # We profile via the standalone module that already exists in this
        # repo (profiler/nsight_profiler.py). It loads the *baseline* model
        # though, not the optimized one. We override that by injecting our
        # variant via the environment.
        os.environ["DSAI_PROFILE_VARIANT"] = variant_name

        # Wrapper script: writes a tiny Python entry that loads the BEST
        # variant and runs the same forward loop with NVTX annotations.
        wrap_py = out_dir / "_nsight_entry.py"
        wrap_py.write_text(_NSIGHT_ENTRY_TEMPLATE.format(
            project_root=PROJECT_ROOT,
            model_name=model_name,
            variant_name=variant_name,
            img_dir=IMG_DIR,
            ann_file=ANN_FILE,
            n_warmup=N_PROFILER_WARM,
            n_active=N_PROFILER_ACT,
        ), encoding="utf-8")

        # --- Run nsys ----------------------------------------------------------
        # Minimal trace flags: enabling cudnn/cublas/osrt tracers together
        # has been observed to segfault nsys 2026.x on T4 hosts. We trace
        # only cuda + nvtx (enough for kernel timelines + our annotations).
        nsys_cmd = [
            "nsys", "profile",
            "--capture-range=cudaProfilerApi",
            "--trace=cuda,nvtx",
            "--cuda-memory-usage=false",
            "--gpuctxsw=false",
            "--force-overwrite=true",
            f"--output={rep_base}",
            "python", "-u", str(wrap_py),
        ]
        print("  cmd: " + " ".join(nsys_cmd))
        r = subprocess.run(nsys_cmd, capture_output=False)
        print(f"  nsys exit code: {r.returncode}")

        rep_path = rep_base.with_suffix(".nsys-rep")
        if not rep_path.exists():
            print(f"  ERROR: {rep_path} not created")
            try: volume.commit()
            except Exception: pass
            return {"model": model_name, "profiler": "nsight",
                    "status": "FAILED", "exit": r.returncode}

        size_mb = rep_path.stat().st_size / 1e6
        print(f"  report      : {rep_path}  ({size_mb:.1f} MB)")

        # --- Extract CSV summaries via `nsys stats` ---------------------------
        # Each report = one .csv in out_dir.
        reports = [
            ("cuda_gpu_kern_sum",  "kern_sum.csv"),     # GPU kernel summary
            ("cuda_gpu_trace",     "gpu_trace.csv"),    # per-kernel timeline
            ("nvtx_sum",           "nvtx_sum.csv"),     # NVTX ranges
            ("cuda_api_sum",       "cuda_api_sum.csv"), # CUDA API calls
            ("cuda_gpu_mem_size_sum", "memops_sum.csv"),# H2D/D2H sizes
        ]
        for rep_name, csv_name in reports:
            try:
                r = subprocess.run(
                    ["nsys", "stats", "--report", rep_name,
                     "--format=csv", "--output", str(out_dir / csv_name.replace(".csv", "")),
                     str(rep_path)],
                    capture_output=True, text=True, timeout=600,
                )
                if r.returncode == 0:
                    # nsys stats writes <output>_<report>.csv -- normalize the name
                    produced = list(out_dir.glob(f"{csv_name.replace('.csv', '')}_*.csv"))
                    if produced:
                        produced[0].rename(out_dir / csv_name)
                        print(f"  stats OK    : {csv_name}")
                    else:
                        print(f"  stats WARN  : {rep_name} produced no file")
                else:
                    print(f"  stats FAIL  : {rep_name}: {r.stderr[:200]}")
            except subprocess.TimeoutExpired:
                print(f"  stats TIMEOUT: {rep_name}")
            except Exception as e:
                print(f"  stats ERROR : {rep_name}: {e}")

        try:
            volume.commit()
        except Exception as e:
            print(f"  WARN: volume.commit failed: {e}")

        return {
            "model": model_name, "variant": variant_name, "profiler": "nsight",
            "report": str(rep_path), "size_mb": round(size_mb, 1),
            "out_dir": str(out_dir),
        }


# Standalone entry script written into the container for nsys to wrap.
# It must NOT import modal (nsys is launching a fresh python process from
# inside the container, modal context is not present). All imports stay
# repo-local.
_NSIGHT_ENTRY_TEMPLATE = '''\
"""nsys-wrapped entry script. Auto-generated by modal_profile.py."""
import sys, os
sys.path.insert(0, "{project_root}")
os.chdir("{project_root}")

import torch
from utils.onestage.data_loader import load_profiling_data

# Load data + build the optimized model
data = load_profiling_data("{img_dir}", "{ann_file}", n=250)
import importlib
from optim.onestage.runner import FULL_VARIANTS, DEFAULT_VARIANTS, RunConfig
from optim.onestage import ModelSpec, detect

mod_path = {{
    "retinanet_r50":   "models.onestage.retinanet_r50",
    "fcos_r50":        "models.onestage.fcos_r50",
    "efficientdet_d4": "models.onestage.efficientdet_d4",
}}["{model_name}"]
family = {{"retinanet_r50": "torchvision", "fcos_r50": "torchvision",
           "efficientdet_d4": "effdet"}}["{model_name}"]
mod = importlib.import_module(mod_path)
mspec = ModelSpec("{model_name}", mod, family, has_map=True)

all_variants = {{v.name: v for v in (*DEFAULT_VARIANTS, *FULL_VARIANTS)}}
spec = all_variants["{variant_name}"]

class _Ctx: pass
ctx = _Ctx()
ctx.profile_data = data
caps = detect()
ctx.config = RunConfig(device="cuda",
                       compile_backend=caps.compile_backend,
                       trt_available=caps.flags["tensorrt"], do_int8=False)

model = mod.load_model("cuda").eval()
optimized = spec.build(model, mspec, ctx)
print("[nsight-entry] model + variant loaded, starting NVTX-annotated loop")

# Re-use the project's NVTX-annotated runner (which calls
# cudaProfilerStart/Stop around the active phase -- matches nsys
# --capture-range=cudaProfilerApi).
from utils.onestage.nsight_profiler import profile_with_nsight
profile_with_nsight(
    model=optimized,
    data=data,
    preprocess_fn=mod.preprocess,
    collate_fn=mod.collate,
    n_warmup={n_warmup},
    n_active={n_active},
    model_name="{model_name}",
    device="cuda",
)
print("[nsight-entry] done")
'''


# ============================================================================
# Quick test: verify nsys is installed
# ============================================================================

@app.function(image=image, gpu="T4", cpu=2.0, memory=4096, timeout=120)
def test_nsys():
    """Sanity check the Nsight Systems install in the image."""
    import subprocess
    print("=" * 60)
    r = subprocess.run(["nsys", "--version"], capture_output=True, text=True)
    print(f"nsys --version: returncode={r.returncode}")
    print(f"  stdout: {r.stdout.strip()}")
    print(f"  stderr: {r.stderr.strip()}")
    r = subprocess.run(["which", "nsys"], capture_output=True, text=True)
    print(f"which nsys: {r.stdout.strip()}")
    print("=" * 60)
    return {"nsys_ok": r.returncode == 0}


# ============================================================================
# Local entrypoint: submit the (model, profiler) pairs in parallel
# ============================================================================

@app.local_entrypoint()
def main(
    models: str = "",         # csv, default = all 3
    profilers: str = "",      # csv: torch | nsight | torch,nsight (default)
):
    """Submit one container per (model, profiler) pair, in parallel."""
    from datetime import datetime

    sel_models = ([m.strip() for m in models.split(",") if m.strip()]
                  or list(BEST_VARIANTS))
    sel_profs  = ([p.strip() for p in profilers.split(",") if p.strip()]
                  or ["torch", "nsight"])

    bad_m = [m for m in sel_models if m not in BEST_VARIANTS]
    if bad_m:
        print(f"Unknown model(s): {bad_m}. Available: {list(BEST_VARIANTS)}")
        return
    bad_p = [p for p in sel_profs if p not in ("torch", "nsight")]
    if bad_p:
        print(f"Unknown profiler(s): {bad_p}. Available: torch, nsight")
        return

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"run_id = {run_id}")
    print(f"models = {sel_models}")
    print(f"profilers = {sel_profs}")
    print(f"output     = /data/profile/{run_id}/")
    print()

    # Build the job list and dispatch with .spawn() so torch + nsight pairs
    # run concurrently in different containers.
    spawns = []
    for m in sel_models:
        if "torch" in sel_profs:
            spawns.append(("torch", m, profile_torch.spawn(m, run_id)))
        if "nsight" in sel_profs:
            spawns.append(("nsight", m, profile_nsight.spawn(m, run_id)))

    print(f"Dispatched {len(spawns)} containers. Waiting...")
    results = []
    for kind, m, fc in spawns:
        try:
            r = fc.get()
            results.append((kind, m, r))
            print(f"  [{kind}] {m}: done")
        except Exception as e:
            print(f"  [{kind}] {m}: FAILED -- {type(e).__name__}: {e}")
            results.append((kind, m, {"status": "FAILED", "error": str(e)}))

    print()
    print("=" * 70)
    print(f"  RUN {run_id} -- SUMMARY")
    print("=" * 70)
    for kind, m, r in results:
        status = r.get("status", "OK") if isinstance(r, dict) else "?"
        ms = r.get("mean_ms", "") if isinstance(r, dict) else ""
        out = r.get("out_dir", "") if isinstance(r, dict) else ""
        print(f"  [{kind:7s}] {m:18s}  status={status:10s}  ms={ms}  out={out}")

    print()
    print(f"Fetch: modal volume get {VOLUME_NAME} profile/{run_id} ./outputs/")
