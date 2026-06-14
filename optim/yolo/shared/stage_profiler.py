"""Per-stage op-level profiler for the YOLO S3 optimization pipeline.

What this does and why
----------------------
Each optimize.py applies a chain of optimization stages (baseline -> conv_bn_fusion
-> amp_fp16 -> ... -> tensorrt_fp16). `benchmark_inference` reports the WALL latency
of each stage, but not WHICH elementary ops got faster. This module runs a short
`torch.profiler` pass right after each stage's benchmark and writes the per-op CUDA
self-time breakdown, then joins all stages into a per-op "multiplication factor"
table (baseline_ms / stage_ms; >1 means the op got faster, <1 a regression).

The op taxonomy (`leaf_op_label`) is IDENTICAL to the notebook protocol cell's
`_tag_protocol` (utils/notebooks/05_run_yolo_benches.ipynb), so the baseline
deliverable breakdown and these optimization-stage breakdowns name ops the same
way and are directly comparable.

Iteration count
---------------
Profiling uses fewer iters than the latency benchmark for speed; relative
proportions are stable at 30 iters. We do NOT use the full 1000-iter protocol here
(n_warmup=10, n_iters=30 by default) because we only need the RELATIVE per-op split,
not a publication-grade absolute latency — that number already comes from
`benchmark_inference` in optimize.py.

Stages torch.profiler cannot decompose (placeholder rows)
---------------------------------------------------------
Two stage kinds run as a single fused/replayed launch sequence, so per-module
forward hooks never fire and the trace cannot be split into Conv/BN/act ops:
  * TensorRT  -> the whole graph is one tuned engine (`execute_async_v3`). Pass
                 is_tensorrt=True; we write ONE row op_type="TRT_fused_engine".
  * CUDA-graph replay / some torch.compile graphs -> `graph.replay()` (or a
                 captured Inductor graph) re-issues all kernels without calling the
                 wrapped module's submodule forwards, so no leaf hook fires. We
                 detect "zero ops tagged" and write ONE row
                 op_type="fused_or_replayed_graph".
Either way the stage still produces a CSV (it is never skipped), so
`compute_speedup_factors` knows the stage ran; the placeholder simply does not join
against the baseline's per-op rows (its op_type is unique), which is the honest
outcome — a fused engine has no per-op decomposition.

shared/__init__.py is frozen: this module is imported DIRECTLY, exactly like
tensorrt_wrapper / compile_util:

    from optim.yolo.shared.stage_profiler import profile_stage_ops, compute_speedup_factors
"""
from __future__ import annotations

import csv
from pathlib import Path

# torch is imported lazily inside the functions that need it so this module (and its
# pure-Python CSV/join helpers) import fine on a machine without torch.

STAGE_OPS_SUBDIR = "stage_ops"
TRT_PLACEHOLDER = "TRT_fused_engine"
FUSED_PLACEHOLDER = "fused_or_replayed_graph"
# op_speedup_factors keeps only ops whose baseline self-time clears this floor (ms).
NOISE_FLOOR_MS = 0.1


# --------------------------------------------------------------------------- taxonomy
def leaf_op_label(m):
    """Classify one leaf nn.Module into the protocol op taxonomy, or None to skip.

    IDENTICAL taxonomy to the notebook protocol cell's _leaf_op_label so the baseline
    and optimization breakdowns are directly comparable:
      Conv1x1 / Conv3x3 / Conv5x5 / Conv{k}x{k} / DepthwConv{k}x{k},
      FrozenBatchNorm / BatchNorm2d / LayerNorm / GroupNorm,
      SiLU / GELU / ReLU / LeakyReLU / Hardswish,
      MaxPool2d / AvgPool2d, Linear / MultiheadAttention / Upsample.
    Unrecognized modules (containers, custom blocks, functional ops) return None and
    are not tagged — matching the protocol cell exactly (no catch-all "Other" tag).
    """
    import torch.nn as nn  # lazy

    cn = type(m).__name__
    # -- Conv2d: 1x1 / 3x3 / 5x5 / depthwise / other ----------------------------
    if isinstance(m, nn.Conv2d):
        k = m.kernel_size if isinstance(m.kernel_size, tuple) else (m.kernel_size, m.kernel_size)
        is_dw = (m.groups == m.in_channels and m.in_channels > 1)
        if is_dw:
            return "DepthwConv{}x{}".format(k[0], k[1])
        if k == (1, 1):
            return "Conv1x1"
        if k == (3, 3):
            return "Conv3x3"
        if k == (5, 5):
            return "Conv5x5"
        return "Conv{}x{}".format(k[0], k[1])
    # -- Normalization ----------------------------------------------------------
    if "FrozenBatchNorm" in cn:
        return "FrozenBatchNorm"
    if isinstance(m, nn.BatchNorm2d):
        return "BatchNorm2d"
    if isinstance(m, nn.LayerNorm):
        return "LayerNorm"
    if isinstance(m, nn.GroupNorm):
        return "GroupNorm"
    # -- Activations ------------------------------------------------------------
    if isinstance(m, nn.SiLU):
        return "SiLU"
    if isinstance(m, nn.GELU):
        return "GELU"
    if isinstance(m, nn.ReLU):
        return "ReLU"
    if isinstance(m, nn.LeakyReLU):
        return "LeakyReLU"
    if isinstance(m, nn.Hardswish):
        return "Hardswish"
    # -- Pooling ----------------------------------------------------------------
    if isinstance(m, nn.MaxPool2d):
        return "MaxPool2d"
    if isinstance(m, (nn.AvgPool2d, nn.AdaptiveAvgPool2d)):
        return "AvgPool2d"
    # -- Linear / MLP / Attention / Upsample ------------------------------------
    if isinstance(m, nn.Linear):
        return "Linear"
    if isinstance(m, nn.MultiheadAttention):
        return "MultiheadAttention"
    if isinstance(m, nn.Upsample):
        return "Upsample"
    return None


# --------------------------------------------------------------------- hook plumbing
def _unwrap_model(m):
    """Peel our known inference wrappers so backbone-scoping is CONSISTENT across
    stages. The baseline profiles model.backbone; the AMP / torch.compile stages
    wrap that model, and the wrapper has no .backbone of its own — without unwrapping
    they would silently fall to the global path and profile a DIFFERENT op set,
    making baseline-vs-stage factors non-comparable. We unwrap only by exact class
    name (AMPWrapper / CUDAGraphWrapper -> .model) and torch.compile's OptimizedModule
    (-> ._orig_mod); a real model that merely happens to own a `.model` attribute
    (e.g. YOLOv7's flat nn.Sequential) is left untouched (it uses the global path)."""
    for _ in range(8):  # bounded; wrappers nest at most a few deep
        if hasattr(m, "_orig_mod"):                 # torch.compile OptimizedModule
            m = m._orig_mod
        elif type(m).__name__ in ("AMPWrapper", "CUDAGraphWrapper") and hasattr(m, "model"):
            m = m.model
        else:
            break
    return m


def _register_op_hooks(model, use_global_fallback):
    """Wrap every recognized leaf op in a record_function('my::op::<label>') region.

    Mirrors the notebook's `_tag_protocol`: models WITH a named .backbone tag only
    their backbone leaves (backbone-scoped); flat models (use_global_fallback=True)
    tag every leaf of the whole model. Returns the list of hook handles to remove.
    """
    from torch.profiler import record_function  # lazy

    handles = []
    ctxs = {}

    def make(tag):
        def pre(_m, _i):
            ctx = record_function(tag)
            ctx.__enter__()
            ctxs[id(_m)] = ctx
        def post(_m, _i, _o):
            ctx = ctxs.pop(id(_m), None)
            if ctx is not None:
                ctx.__exit__(None, None, None)
        return pre, post

    core = _unwrap_model(model)
    bb = getattr(core, "backbone", None)
    leaf_root = core if (use_global_fallback or bb is None) else bb
    for _, m in leaf_root.named_modules():
        lbl = leaf_op_label(m)
        if lbl is not None:
            pre, post = make("my::op::" + lbl)
            handles.append(m.register_forward_pre_hook(pre))
            handles.append(m.register_forward_hook(post))
    return handles


def _self_cuda_us(ev):
    """self CUDA time (microseconds) across torch versions (cuda/device naming)."""
    for attr in ("self_cuda_time_total", "self_device_time_total"):
        v = getattr(ev, attr, None)
        if v:
            return float(v)
    return 0.0


def _profile_op_self_times(model, x, n_warmup, n_iters, use_global_fallback):
    """Run torch.profiler over n_iters forwards; return {op_label: total_self_us}.

    Returns {} (caller writes a placeholder) if no leaf hook fired — the case for a
    CUDA-graph replay / fused torch.compile graph that never calls submodule forwards
    — or if profiling raised.
    """
    import torch
    from torch.profiler import profile, ProfilerActivity

    handles = _register_op_hooks(model, use_global_fallback)
    op_us = {}
    try:
        if hasattr(model, "eval"):
            model.eval()
        with torch.inference_mode():
            for _ in range(n_warmup):
                model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            with torch.inference_mode():
                for _ in range(n_iters):
                    model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        for ev in prof.key_averages():
            if ev.key.startswith("my::op::"):
                op_us[ev.key[len("my::op::"):]] = op_us.get(ev.key[len("my::op::"):], 0.0) + _self_cuda_us(ev)
    except Exception as e:  # noqa: BLE001 — never abort the pipeline for a profile pass
        print(f"  [stage_profiler] op profiling failed ({e!r}); writing placeholder row")
        op_us = {}
    finally:
        for h in handles:
            h.remove()
    return op_us


# ------------------------------------------------------------------------ CSV helpers
def _write_ops_csv(path, rows):
    """rows: list of (op_type, mean_ms, pct_of_total). Writes the stage_ops CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op_type", "mean_ms", "pct_of_total"])
        for op, mean_ms, pct in rows:
            w.writerow([op, round(float(mean_ms), 6), round(float(pct), 3)])


def _read_ops_csv(path):
    """Read a stage_ops CSV -> {op_type: mean_ms}. Missing file -> {}."""
    path = Path(path)
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                out[row["op_type"]] = float(row["mean_ms"])
            except (KeyError, ValueError, TypeError):
                continue
    return out


# ----------------------------------------------------------------------- public API
def profile_stage_ops(model, x, stage_name, output_dir,
                      n_warmup=10, n_iters=30,
                      use_global_fallback=False,
                      is_tensorrt=False, total_mean_ms=None):
    """Run torch.profiler on model(x) and write stage_ops/<stage_name>_ops.csv.

    Columns: op_type, mean_ms, pct_of_total.

    Profiling uses fewer iters than the latency benchmark for speed; relative
    proportions are stable at 30 iters (the absolute per-stage latency already comes
    from benchmark_inference in optimize.py).

    Parameters
    ----------
    model, x : the EXACT model object benchmarked for this stage and its input. Must
        be called immediately after that stage's benchmark_inference — the models are
        mutated in place across stages (conv_bn_fusion folds BN -> Identity, AMP/
        compile wrap it), so profiling later would profile the wrong graph.
    stage_name : str        -> the output filename stem.
    output_dir : path-like  -> per-model dir; the CSV lands in output_dir/stage_ops/.
    use_global_fallback : True for flat models (YOLOv7/v7x) with no named .backbone —
        tags every leaf of the whole model, exactly like Task 3's protocol-cell fix.
    is_tensorrt : True for the TensorRT stage — torch.profiler cannot decompose a TRT
        engine (it runs as one fused kernel), so we write a single placeholder row
        op_type="TRT_fused_engine", mean_ms=total_mean_ms, pct=100. Never skipped, so
        the factor table records that TRT ran.
    total_mean_ms : the stage's benchmark_inference mean_ms. Used as the placeholder
        row's mean (TRT, or a fused/replayed graph that exposes no per-op hooks).
    """
    out_dir = Path(output_dir) / STAGE_OPS_SUBDIR
    csv_path = out_dir / f"{stage_name}_ops.csv"

    # TensorRT: one fused engine -> not decomposable. Placeholder row, no profiling.
    if is_tensorrt:
        _write_ops_csv(csv_path, [(TRT_PLACEHOLDER, float(total_mean_ms or 0.0), 100.0)])
        print(f"  [stage_profiler] {stage_name}: TRT engine (single fused kernel) -> {csv_path.name}")
        return csv_path

    op_us = _profile_op_self_times(model, x, n_warmup, n_iters, use_global_fallback)
    total = sum(op_us.values())
    if total <= 0:
        # CUDA-graph replay / fused torch.compile graph: no leaf forward hook fired.
        mean = float(total_mean_ms) if total_mean_ms is not None else 0.0
        _write_ops_csv(csv_path, [(FUSED_PLACEHOLDER, mean, 100.0)])
        print(f"  [stage_profiler] {stage_name}: no per-op hooks fired "
              f"(fused/replayed graph) -> placeholder {csv_path.name}")
        return csv_path

    rows = [(op, us / 1e3 / n_iters, us / total * 100.0)
            for op, us in sorted(op_us.items(), key=lambda kv: -kv[1])]
    _write_ops_csv(csv_path, rows)
    print(f"  [stage_profiler] {stage_name}: {len(rows)} op types -> {csv_path.name}")
    return csv_path


def compute_speedup_factors(model_name, stages, output_dir):
    """Join all stage_ops/<stage>_ops.csv files and write op_speedup_factors.csv.

    factor[op, stage] = baseline_mean_ms[op] / stage_mean_ms[op]   (>1 = faster).

    Output columns: op_type, baseline_ms, <stage>_ms..., <stage>_factor...
    (one column pair per NON-baseline stage). One row per op type that appears in the
    baseline stage with mean_ms > NOISE_FLOOR_MS (0.1 ms) — noise-level ops dropped.
    The fused/TRT placeholder rows carry unique op_types, so they never join against a
    real baseline op (the honest result: a fused engine has no per-op factor).

    `stages` must be the in-order stage-name list for this model; stages[0] is the
    baseline reference.
    """
    out_dir = Path(output_dir)
    stage_dir = out_dir / STAGE_OPS_SUBDIR
    stage_ops = {st: _read_ops_csv(stage_dir / f"{st}_ops.csv") for st in stages}

    baseline = stages[0]
    base_ops = stage_ops.get(baseline, {})
    other = list(stages[1:])

    cols = (["op_type", "baseline_ms"]
            + [f"{st}_ms" for st in other]
            + [f"{st}_factor" for st in other])
    rows = []
    for op, base_ms in sorted(base_ops.items(), key=lambda kv: -kv[1]):
        if base_ms <= NOISE_FLOOR_MS:
            continue
        row = {"op_type": op, "baseline_ms": round(base_ms, 4)}
        for st in other:
            sm = stage_ops.get(st, {}).get(op)
            row[f"{st}_ms"] = round(sm, 4) if isinstance(sm, (int, float)) else ""
            row[f"{st}_factor"] = (round(base_ms / sm, 3)
                                   if isinstance(sm, (int, float)) and sm > 0 else "")
        rows.append(row)

    csv_path = out_dir / "op_speedup_factors.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  [stage_profiler] wrote {csv_path}  ({len(rows)} op rows, "
          f"{len(other)} stages vs baseline)")
    return csv_path
