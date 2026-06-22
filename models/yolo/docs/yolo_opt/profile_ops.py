"""
profile_ops.py — STEP 1 of the optimisation pipeline.

Goal: for each of the 5 YOLO configs, decompose forward-pass latency by
      (a) operator type    — Conv2d, SiLU, BatchNorm, Add, Concat, Upsample, MaxPool, MatMul
      (b) macro stage      — backbone / neck / head
      (c) tensor footprint — to flag memory-bound vs compute-bound ops (roofline)

Two complementary tools are used:
  1. torch.profiler with the kineto CUDA backend -> per-op µs and CUDA mem.
  2. A monkey-patched forward-hook timer that aggregates by nn.Module class.

Why both? torch.profiler gives op-level granularity (catches the SiLU split into
sigmoid+mul, the implicit aten::add for residuals, etc.), but it cannot tell you
that those ops belong to a 'C2f' block. Forward hooks give module-level
attribution which is what architects reason about.

Output: <cfg>_ops.csv and <cfg>_modules.csv per config, plus a console summary.
"""
from __future__ import annotations
import argparse, time, json, csv
from collections import defaultdict
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function

from models import load, dummy_input, MODEL_ZOO, ALL_MODELS

# Op categories we want to bucket aten ops into.
# Keep this small — the goal is to answer "where does the time go" at a glance.
OP_BUCKETS: dict[str, tuple[str, ...]] = {
    "Conv":      ("aten::conv2d", "aten::convolution", "aten::cudnn_convolution",
                  "aten::_convolution", "aten::mkldnn_convolution"),
    "BN":        ("aten::batch_norm", "aten::native_batch_norm", "aten::cudnn_batch_norm"),
    "SiLU":      ("aten::silu", "aten::silu_", "aten::sigmoid", "aten::mul"),
    "Add":       ("aten::add", "aten::add_"),
    "Concat":    ("aten::cat",),
    "Upsample":  ("aten::upsample_nearest2d", "aten::upsample_bilinear2d"),
    "Pool":      ("aten::max_pool2d", "aten::adaptive_avg_pool2d"),
    "MatMul":    ("aten::matmul", "aten::bmm", "aten::linear", "aten::addmm"),  # C2PSA attn (v11)
    "Slice/View":("aten::slice", "aten::select", "aten::view", "aten::reshape",
                  "aten::contiguous", "aten::permute", "aten::transpose"),
}

def bucket_of(op_name: str) -> str:
    for bucket, prefixes in OP_BUCKETS.items():
        if any(op_name.startswith(p) for p in prefixes):
            return bucket
    return "Other"


# --------------------------------------------------------------------------- #
# 1) torch.profiler — per-op timing                                            #
# --------------------------------------------------------------------------- #

def profile_ops(model: torch.nn.Module, x: torch.Tensor,
                warmup: int = 20, iters: int = 100) -> dict[str, dict]:
    """Returns {op_bucket: {cuda_us, cpu_us, count, mem_kb}}."""
    # warmup — cuDNN benchmark + first-call compilation
    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()

    activities = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=activities, record_shapes=False,
                 profile_memory=True, with_stack=False) as prof, \
         torch.inference_mode():
        for _ in range(iters):
            with record_function("forward"):
                model(x)
        torch.cuda.synchronize()

    agg: dict[str, dict] = defaultdict(lambda: dict(cuda_us=0, cpu_us=0, count=0, mem_kb=0))
    for ev in prof.key_averages():
        b = bucket_of(ev.key)
        # times come back as raw microseconds aggregated over `iters`
        agg[b]["cuda_us"] += ev.cuda_time_total
        agg[b]["cpu_us"]  += ev.cpu_time_total
        agg[b]["count"]   += ev.count
        agg[b]["mem_kb"]  += max(0, ev.cuda_memory_usage) / 1024.0

    # normalise to per-iteration
    for b in agg:
        agg[b]["cuda_us"] /= iters
        agg[b]["cpu_us"]  /= iters
    return dict(agg)


# --------------------------------------------------------------------------- #
# 2) Forward-hook timing — per-module class                                    #
# --------------------------------------------------------------------------- #

class ModuleTimer:
    """CUDA-event based per-module timing. Negligible overhead vs torch.profiler."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.t: dict[str, list[float]] = defaultdict(list)
        self.handles = []
        self._starts: dict[str, torch.cuda.Event] = {}

    def _pre(self, name):
        def hook(_mod, _inp):
            ev = torch.cuda.Event(enable_timing=True); ev.record()
            self._starts[name] = ev
        return hook

    def _post(self, name):
        def hook(_mod, _inp, _out):
            end = torch.cuda.Event(enable_timing=True); end.record()
            self.model._last_end = (self._starts[name], end, name)  # stash; sync later
            # we can't read elapsed_time() yet — needs sync. Save the events.
            self.t[name].append((self._starts[name], end))
        return hook

    def attach(self):
        for n, m in self.model.named_modules():
            if not list(m.children()):           # leaf modules only
                self.handles.append(m.register_forward_pre_hook(self._pre(n)))
                self.handles.append(m.register_forward_hook(self._post(n)))

    def detach(self):
        for h in self.handles: h.remove()
        self.handles.clear()

    def collect(self) -> dict[str, dict]:
        torch.cuda.synchronize()
        by_class: dict[str, dict] = defaultdict(lambda: dict(ms=0.0, n=0))
        for name, evs in self.t.items():
            cls = name.split(".")[-1] or type(dict(self.model.named_modules())[name]).__name__
            mod = dict(self.model.named_modules())[name]
            key = type(mod).__name__
            total = sum(s.elapsed_time(e) for s, e in evs)   # ms
            by_class[key]["ms"] += total
            by_class[key]["n"]  += len(evs)
        # mean ms per call
        for k, v in by_class.items():
            v["mean_ms"] = v["ms"] / max(v["n"], 1)
        return dict(by_class)


# --------------------------------------------------------------------------- #
# 3) Macro stage attribution (backbone / neck / head)                          #
# --------------------------------------------------------------------------- #

def stage_of(name: str) -> str:
    """Ultralytics models expose model.model as a nn.Sequential of indexed blocks.
    By convention: backbone = first ~10, neck = SPPF/upsampling/concat, head = Detect."""
    if "Detect" in name or "v10Detect" in name or ".head" in name:
        return "head"
    if "SPPF" in name or "Upsample" in name or "Concat" in name:
        return "neck"
    return "backbone"


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def run_one(cfg: str, size: int, batch: int, iters: int, outdir: Path,
            fused: bool = True):
    print(f"\n=== {cfg} @ {size}x{size}, bs={batch}, fused={fused} ===")
    # For YOLO-Opt we want the *deploy* graph in the profile — that's what
    # actually ships. fused=True is a no-op for ultralytics models.
    _, model = load(cfg, fused=fused if cfg.startswith("yoloopt") else False)
    x = dummy_input(batch=batch, size=size)

    # half() optional — keep FP32 here so we measure the *baseline* the user
    # will later compare INT8/FP16 against. The FP16/INT8 numbers come from
    # benchmark.py once we have a TRT engine.
    op_stats = profile_ops(model, x, iters=iters)

    timer = ModuleTimer(model); timer.attach()
    with torch.inference_mode():
        for _ in range(iters):
            model(x)
    timer.detach()
    mod_stats = timer.collect()

    # console summary
    total_us = sum(v["cuda_us"] for v in op_stats.values())
    print(f"  total CUDA time per forward: {total_us/1000:.2f} ms")
    print(f"  {'op':<12} {'cuda µs':>10} {'%':>6} {'count':>8}")
    for b, v in sorted(op_stats.items(), key=lambda kv: -kv[1]["cuda_us"]):
        pct = 100 * v["cuda_us"] / total_us
        print(f"  {b:<12} {v['cuda_us']:>10.1f} {pct:>5.1f}% {v['count']:>8}")

    # csv dumps
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / f"{cfg}_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op_bucket", "cuda_us_per_iter", "cpu_us_per_iter", "count", "mem_kb"])
        for b, v in op_stats.items():
            w.writerow([b, f"{v['cuda_us']:.2f}", f"{v['cpu_us']:.2f}", v["count"], f"{v['mem_kb']:.1f}"])
    with open(outdir / f"{cfg}_modules.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module_class", "total_ms", "calls", "mean_ms"])
        for k, v in sorted(mod_stats.items(), key=lambda kv: -kv[1]["ms"]):
            w.writerow([k, f"{v['ms']:.3f}", v["n"], f"{v['mean_ms']:.4f}"])
    print(f"  -> wrote {outdir}/{cfg}_{{ops,modules}}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs", nargs="+", default=ALL_MODELS,
                    help=f"any of {ALL_MODELS}")
    ap.add_argument("--size",  type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--out",   default="results/profile")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required for kineto profiling"
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    for cfg in args.cfgs:
        run_one(cfg, args.size, args.batch, args.iters, out)
