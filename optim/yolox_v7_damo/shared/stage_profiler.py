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

Recovering a REAL per-op TRT breakdown (`profile_trt_stage_ops`)
----------------------------------------------------------------
`torch.profiler` is blind to the fused engine, but TensorRT itself exposes per-layer
timings through `trt.IProfiler.report_layer_time(layer_name, ms)`. `profile_trt_stage_ops`
attaches such a profiler to the engine's `IExecutionContext` (the `_context` inside
`TensorRTWrapper`), runs n_iters profiled forwards, maps each TRT layer name to the
SAME op taxonomy via a name-matching heuristic (`_trt_layer_to_op`), and writes a real
`{stage_name}_ops.csv` whose op_types JOIN against the baseline rows in
`compute_speedup_factors` — giving genuine TRT multiplication factors instead of the
non-joining `TRT_fused_engine` placeholder. It degrades gracefully (prints a warning,
falls back to the placeholder row) whenever `tensorrt`/`IProfiler` is unavailable, the
wrapper used the torch_tensorrt backend (no `_context`), or the profiler reports
nothing — so it is always safe to call in place of `profile_stage_ops(..., is_tensorrt=True)`.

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

# The synthesized end-to-end-comparable convolution aggregate (FIX B). It is the SUM
# of every conv-like op (Conv1x1/Conv3x3/Conv5x5/Conv{k}x{k}/DepthwConv{k}x{k} in the
# eager taxonomy; the coarse "Conv"/"Conv1x1"/... buckets TRT exposes), so it has a
# value in EVERY stage column including TensorRT (whose engine fuses away the
# per-kernel-size split) — the one row comparable baseline -> ... -> TRT.
CONV_TOTAL = "Conv_total"

# ---------------------------------------------------------------- explicit sentinels
# FIX D: a cell is NEVER silently blank. When a stage has no numeric value for an op it
# carries exactly one of these strings, each naming WHY the number is absent:
SENT_FUSED_INTO_CONV = "fused_into_conv"          # BN folded into its Conv (conv_bn_fusion)
SENT_OPAQUE          = "opaque_compiled_graph"    # compiled/replayed graph, no per-op hooks
SENT_TRT_NOT_SEP     = "trt_fused_not_separable"  # TensorRT fused the op away; not isolable
SENT_BELOW_THRESHOLD = "below_threshold"          # profiled per-op but under the noise floor
SENT_STAGE_NOT_RUN   = "stage_not_run"            # the stage's CSV is absent (not profiled)
SENT_NOT_IN_PIPELINE = "stage_not_in_pipeline"    # cross-model only: model never runs this stage

# ---------------------------------------------------------- per-stage profiling granularity
# Recorded per stage in op_speedup_factors_meta.csv so a reader knows why a column has
# (or lacks) per-op detail. The first three are the spec's three named granularities.
GRAN_PER_OP    = "per_op"                    # torch.profiler decomposed it per op
GRAN_FUSED     = "fused_graph_total_only"    # lone fused_or_replayed_graph row
GRAN_TRT_COARSE = "trt_coarse_buckets"       # TRT IProfiler coarse buckets (Conv split lost)
GRAN_TRT_FUSED = "trt_fused_not_separable"   # lone TRT_fused_engine placeholder
GRAN_MISSING   = "stage_not_run"             # CSV absent (pipeline not run for this stage)

_GRAN_NOTE = {
    GRAN_PER_OP:     "torch.profiler decomposed this stage into per-op CUDA self-times",
    GRAN_FUSED:      "compiled/replayed graph: no submodule forward hooks fired; only the stage total is known",
    GRAN_TRT_COARSE: "TensorRT IProfiler per-layer times, coarsely bucketed (Conv kernel-size split lost to fusion); use the Conv_total row for the comparable aggregate",
    GRAN_TRT_FUSED:  "TensorRT engine ran as one fused launch; per-layer profiling unavailable (placeholder row only)",
    GRAN_MISSING:    "stage_ops CSV not present (stage not profiled / pipeline not run yet)",
}


# ----------------------------------------------------- op classification + cell resolution
def _is_conv_like(op):
    """True for any convolution op the taxonomy emits (eager Conv1x1/Conv3x3/... or the
    coarse TRT 'Conv' bucket), EXCLUDING the synthesized CONV_TOTAL itself and the
    fused/TRT placeholders, so summing conv-like rows never double-counts CONV_TOTAL."""
    if op in (CONV_TOTAL, FUSED_PLACEHOLDER, TRT_PLACEHOLDER):
        return False
    return op.startswith("Conv") or op.startswith("DepthwConv")


def _is_bn_like(op):
    """BatchNorm ops that conv_bn_fusion folds into the preceding Conv at inference."""
    return op in ("BatchNorm2d", "FrozenBatchNorm")


def _classify_granularity(stage_name, ops, present):
    """Classify a stage CSV's profiling granularity (see GRAN_* above).

    ops: {op_type: mean_ms} read from the CSV; present: whether the CSV file exists.
    """
    if not present or not ops:
        return GRAN_MISSING
    keys = set(ops.keys())
    if keys == {FUSED_PLACEHOLDER}:
        return GRAN_FUSED
    if keys == {TRT_PLACEHOLDER}:
        return GRAN_TRT_FUSED
    if "tensorrt" in stage_name:
        return GRAN_TRT_COARSE
    return GRAN_PER_OP


def _resolve_op_ms(op, stage_idx, ops, gran, conv_bn_idx):
    """Resolve one op's value in one stage: a numeric mean_ms, or the sentinel that
    explains its absence (FIX A/C/D). stage_idx is the op's stage index in the model's
    ordered stage list; conv_bn_idx is the index of 'conv_bn_fusion' (or None)."""
    m = ops.get(op)
    if isinstance(m, (int, float)) and m > 0:
        return round(float(m), 4)
    if gran == GRAN_MISSING:
        return SENT_STAGE_NOT_RUN
    if gran == GRAN_FUSED:
        return SENT_OPAQUE
    if gran in (GRAN_TRT_FUSED, GRAN_TRT_COARSE):
        # Engine fused this eager-taxonomy op away (or renamed it past the matcher);
        # the comparable convolution number lives in the CONV_TOTAL row instead.
        return SENT_TRT_NOT_SEP
    # gran == GRAN_PER_OP: the stage WAS decomposed per op, yet this op is not here.
    if _is_bn_like(op) and conv_bn_idx is not None and stage_idx >= conv_bn_idx:
        return SENT_FUSED_INTO_CONV    # BN was folded into its Conv at/ before this stage
    return SENT_BELOW_THRESHOLD


def _resolve_conv_total_ms(ops, gran):
    """Resolve the CONV_TOTAL aggregate for one stage = sum of its conv-like rows."""
    if gran in (GRAN_PER_OP, GRAN_TRT_COARSE):
        s = sum(v for k, v in ops.items() if _is_conv_like(k) and isinstance(v, (int, float)))
        return round(s, 4) if s > 0 else SENT_BELOW_THRESHOLD
    if gran == GRAN_FUSED:
        return SENT_OPAQUE
    if gran == GRAN_TRT_FUSED:
        return SENT_TRT_NOT_SEP
    return SENT_STAGE_NOT_RUN


def _factor(numer, denom):
    """baseline_or_prev / stage factor (>1 = faster). Numeric only when both operands
    are numeric; otherwise propagate the limiting sentinel (the stage's own first)."""
    if isinstance(numer, (int, float)) and isinstance(denom, (int, float)) and denom > 0:
        return round(numer / denom, 3)
    if isinstance(denom, str):
        return denom
    if isinstance(numer, str):
        return numer
    return SENT_BELOW_THRESHOLD


def _stage_tables(model_stages, output_dir):
    """Read every stage's CSV for a model -> ({stage: {op: ms}}, {stage: granularity})."""
    stage_dir = Path(output_dir) / STAGE_OPS_SUBDIR
    stage_ops, gran = {}, {}
    for st in model_stages:
        path = stage_dir / f"{st}_ops.csv"
        present = path.exists()
        ops = _read_ops_csv(path)
        stage_ops[st] = ops
        gran[st] = _classify_granularity(st, ops, present)
    return stage_ops, gran


def _op_universe(model_stages, stage_ops):
    """Baseline op rows above the noise floor, ordered by baseline_ms descending. The
    synthesized CONV_TOTAL headline row is added by the callers (prepended), not here."""
    base = stage_ops.get(model_stages[0], {})
    rows = [(op, ms) for op, ms in base.items()
            if op not in (FUSED_PLACEHOLDER, TRT_PLACEHOLDER, CONV_TOTAL)
            and isinstance(ms, (int, float)) and ms > NOISE_FLOOR_MS]
    rows.sort(key=lambda kv: -kv[1])
    return [op for op, _ in rows]


def _resolve_row_ms(op, model_stages, stage_ops, gran, conv_bn_idx):
    """{stage: ms(number|sentinel)} for one op across all of a model's stages."""
    out = {}
    for i, st in enumerate(model_stages):
        if op == CONV_TOTAL:
            out[st] = _resolve_conv_total_ms(stage_ops[st], gran[st])
        else:
            out[st] = _resolve_op_ms(op, i, stage_ops[st], gran[st], conv_bn_idx)
    return out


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


# ----------------------------------------------------------------- TRT IProfiler path
def _trt_layer_to_op(layer_name):
    """Map one TensorRT layer name to the protocol op taxonomy (name-matching heuristic).

    A TRT engine layer name is derived from the ONNX node(s) it fused, e.g.
    "Conv_42 + Relu_43" or ".../conv3x3/Conv". We have no nn.Module to classify (the
    graph is gone), so we pattern-match the name. Substrings are checked IN ORDER,
    case-insensitive, first match wins:
        "conv"                       -> Conv1x1/Conv3x3/Conv5x5 if the kernel size is
                                        encoded in the name, else generic "Conv"
        "pool"                       -> MaxPool2d
        "relu"                       -> ReLU
        "silu" | ("sigmoid"+"mul")   -> SiLU   (SiLU = x * sigmoid(x); TRT often keeps
                                                the sigmoid/mul names after fusion)
        "bn" | "norm"                -> BatchNorm2d
        "upsample" | "resize"        -> Upsample
        anything else                -> other_trt_layer  (no baseline counterpart;
                                        compute_speedup_factors drops it on the join)
    The Conv1x1/Conv3x3 outputs match the baseline taxonomy exactly, so they JOIN and
    yield a real TRT factor; "Conv"/"other_trt_layer" have no baseline row and drop out.
    """
    n = layer_name.lower()
    if "conv" in n:
        if "1x1" in n or "1 x 1" in n:
            return "Conv1x1"
        if "3x3" in n or "3 x 3" in n:
            return "Conv3x3"
        if "5x5" in n or "5 x 5" in n:
            return "Conv5x5"
        return "Conv"
    if "pool" in n:
        return "MaxPool2d"
    if "relu" in n:
        return "ReLU"
    if "silu" in n or ("sigmoid" in n and "mul" in n):
        return "SiLU"
    if "bn" in n or "norm" in n:
        return "BatchNorm2d"
    if "upsample" in n or "resize" in n:
        return "Upsample"
    return "other_trt_layer"


def _rows_to_df(rows):
    """Build the returned DataFrame (op_type, mean_ms, pct_of_total). pandas is
    imported lazily so this module still imports on a box without pandas; if pandas is
    genuinely absent we return None (the CSV is written regardless)."""
    try:
        import pandas as pd  # noqa: PLC0415 — lazy, Colab-only dependency
    except Exception:  # noqa: BLE001
        return None
    return pd.DataFrame(rows, columns=["op_type", "mean_ms", "pct_of_total"])


def _trt_layer_op_rows(trt_wrapper, x, n_warmup, n_iters):
    """Profile the engine with a trt.IProfiler and return per-op-type rows.

    Returns (rows, fellback, reason): on the happy path rows is a list of
    (op_type, mean_ms, pct_of_total) and fellback is False; otherwise rows is [] ,
    fellback is True and reason explains why the IProfiler path was unusable (the
    caller then writes the single-fused-engine placeholder).
    """
    try:
        import tensorrt as trt  # noqa: PLC0415 — optional, only present after trt install
    except Exception as e:  # noqa: BLE001
        return [], True, f"tensorrt import failed ({e!r})"
    if not hasattr(trt, "IProfiler"):
        return [], True, "trt.IProfiler is unavailable in this tensorrt build"

    # The IExecutionContext lives at TensorRTWrapper._context (the ONNX -> tensorrt API
    # path). The torch_tensorrt backend has no such context (it is a compiled module),
    # so per-layer profiling is not reachable there -> graceful fallback.
    ctx = getattr(trt_wrapper, "_context", None)
    if ctx is None:
        return [], True, (f"no IExecutionContext "
                          f"(backend={getattr(trt_wrapper, 'backend', '?')})")

    class _LayerTimeProfiler(trt.IProfiler):
        """Accumulate {layer_name: total_ms} across all profiled engine runs."""
        def __init__(self):
            trt.IProfiler.__init__(self)
            self.times = {}

        def report_layer_time(self, layer_name, ms):  # called once per layer per run
            self.times[layer_name] = self.times.get(layer_name, 0.0) + float(ms)

    import torch  # lazy
    profiler = _LayerTimeProfiler()
    try:
        with torch.no_grad():
            for _ in range(n_warmup):                 # un-profiled warmup
                trt_wrapper(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ctx.profiler = profiler                       # attach AFTER warmup
        with torch.no_grad():
            for _ in range(n_iters):                  # profiled iters
                trt_wrapper(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        return [], True, f"profiled engine run failed ({e!r})"
    finally:
        try:
            ctx.profiler = None                       # detach so later calls are clean
        except Exception:  # noqa: BLE001
            pass

    if not profiler.times:
        return [], True, "IProfiler reported no layer times"

    # layer -> op_type, mean ms per inference, grouped + summed.
    op_ms = {}
    for layer_name, total_ms in profiler.times.items():
        op = _trt_layer_to_op(layer_name)
        op_ms[op] = op_ms.get(op, 0.0) + total_ms / n_iters
    total = sum(op_ms.values())
    if total <= 0:
        return [], True, "all profiled layers measured 0 ms"

    # pct over the FULL total, THEN drop sub-noise-floor ops (per the stage schema).
    rows = [(op, mean_ms, mean_ms / total * 100.0)
            for op, mean_ms in sorted(op_ms.items(), key=lambda kv: -kv[1])
            if mean_ms >= NOISE_FLOOR_MS]
    if not rows:
        return [], True, "all op rows below the 0.1 ms noise floor"
    return rows, False, ""


def profile_trt_stage_ops(trt_wrapper, x, output_dir, n_warmup=10, n_iters=30,
                          stage_name="tensorrt_fp16", total_mean_ms=None):
    """TRT-native per-op profiling — the IProfiler counterpart to profile_stage_ops.

    Where `profile_stage_ops(..., is_tensorrt=True)` can only emit the single
    `TRT_fused_engine` placeholder (torch.profiler sees one fused launch), this attaches
    a `trt.IProfiler` to the engine's execution context, decomposes the engine into
    per-layer times, maps them onto the protocol op taxonomy (`_trt_layer_to_op`), and
    writes a REAL `stage_ops/{stage_name}_ops.csv` (columns op_type, mean_ms,
    pct_of_total — identical schema to every other stage). Those op_types JOIN against
    the baseline rows in `compute_speedup_factors`, producing genuine TRT factors.

    Drop-in: call it instead of `profile_stage_ops(..., is_tensorrt=True)` right after
    the stage's `benchmark_inference`. Degrades gracefully — if tensorrt / IProfiler is
    unavailable, the wrapper used the torch_tensorrt backend (no execution context), or
    the profiler reports nothing, it prints a warning and writes the same
    `TRT_fused_engine` placeholder the old path did, so the pipeline never breaks.

    Parameters
    ----------
    trt_wrapper : the benchmarked `TensorRTWrapper` (its `_context` is profiled).
    x          : the engine input tensor.
    output_dir : per-model dir; the CSV lands in output_dir/stage_ops/.
    stage_name : output filename stem (default "tensorrt_fp16").
    total_mean_ms : the stage's benchmark_inference mean_ms — used as the placeholder
        row's mean on graceful fallback only.

    Returns
    -------
    pandas.DataFrame with columns (op_type, mean_ms, pct_of_total) — the rows written
    to the CSV (the placeholder row on fallback), or None if pandas is not installed.
    """
    out_dir = Path(output_dir) / STAGE_OPS_SUBDIR
    csv_path = out_dir / f"{stage_name}_ops.csv"

    rows, fellback, reason = _trt_layer_op_rows(trt_wrapper, x, n_warmup, n_iters)
    if fellback:
        rows = [(TRT_PLACEHOLDER, float(total_mean_ms or 0.0), 100.0)]
        _write_ops_csv(csv_path, rows)
        print(f"  [stage_profiler] {stage_name}: TRT IProfiler unavailable ({reason}); "
              f"wrote {TRT_PLACEHOLDER} placeholder -> {csv_path.name}")
    else:
        # FIX B.1: append a Conv_total aggregate (sum of all conv-like buckets). Post-
        # fusion TRT cannot split Conv1x1 vs Conv3x3, so this aggregate is the row that
        # JOINS the baseline's summed Conv_total in the sequential table. It is an
        # OVERLAP row (its ms is already counted inside the individual Conv* buckets), so
        # pct_of_total deliberately pushes the column sum past 100 — documented, and the
        # join's _is_conv_like() excludes Conv_total so the sum is never double-counted.
        total_real = sum(mean_ms for _, mean_ms, _ in rows) or 1.0
        conv_total = sum(mean_ms for op, mean_ms, _ in rows if _is_conv_like(op))
        if conv_total > 0:
            rows = list(rows) + [(CONV_TOTAL, conv_total, conv_total / total_real * 100.0)]
        _write_ops_csv(csv_path, rows)
        print(f"  [stage_profiler] {stage_name}: TRT IProfiler -> {len(rows)} op types "
              f"(incl. {CONV_TOTAL}) -> {csv_path.name}")
    return _rows_to_df(rows)


def _write_meta_csv(out_dir, model_stages, gran):
    """op_speedup_factors_meta.csv: one row per stage recording its profiling
    granularity (FIX A.3), so a reader knows WHY a stage column has no per-op detail."""
    meta_path = Path(out_dir) / "op_speedup_factors_meta.csv"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "profiling_granularity", "note"])
        for st in model_stages:
            g = gran.get(st, GRAN_MISSING)
            w.writerow([st, g, _GRAN_NOTE.get(g, "")])
    return meta_path


def compute_speedup_factors(model_name, stages, output_dir):
    """Join all stage_ops/<stage>_ops.csv files and write op_speedup_factors.csv.

    factor[op, stage] = baseline_mean_ms[op] / stage_mean_ms[op]   (>1 = faster).

    Output columns: op_type, baseline_ms, <stage>_ms..., <stage>_factor...
    (one column pair per NON-baseline stage). One row per op type that appears in the
    baseline with mean_ms > NOISE_FLOOR_MS (0.1 ms), PLUS a synthesized `Conv_total`
    headline row (FIX B) that sums every conv-like op so it is comparable end-to-end
    across all stages including TensorRT.

    FIX A/C/D — no cell is ever silently blank. Where a stage has no number for an op,
    the cell carries an explicit sentinel naming why (opaque_compiled_graph for a fused
    /replayed graph; trt_fused_not_separable for a TRT-fused op; fused_into_conv for a
    BatchNorm absorbed by conv_bn_fusion; below_threshold / stage_not_run otherwise).
    A sibling op_speedup_factors_meta.csv records each stage's profiling granularity.

    `stages` must be the in-order stage-name list for this model; stages[0] is the
    baseline reference.
    """
    out_dir = Path(output_dir)
    stage_ops, gran = _stage_tables(stages, out_dir)
    baseline = stages[0]
    other = list(stages[1:])
    conv_bn_idx = stages.index("conv_bn_fusion") if "conv_bn_fusion" in stages else None

    cols = (["op_type", "baseline_ms"]
            + [f"{st}_ms" for st in other]
            + [f"{st}_factor" for st in other])
    rows = []
    for op in [CONV_TOTAL] + _op_universe(stages, stage_ops):   # Conv_total = headline row
        ms_row = _resolve_row_ms(op, stages, stage_ops, gran, conv_bn_idx)
        base_ms = ms_row[baseline]
        row = {"op_type": op, "baseline_ms": base_ms}
        for st in other:
            row[f"{st}_ms"] = ms_row[st]
            row[f"{st}_factor"] = _factor(base_ms, ms_row[st])
        rows.append(row)

    csv_path = out_dir / "op_speedup_factors.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    _write_meta_csv(out_dir, stages, gran)
    print(f"  [stage_profiler] wrote {csv_path}  ({len(rows)} op rows incl. {CONV_TOTAL}, "
          f"{len(other)} stages vs baseline) + op_speedup_factors_meta.csv")
    return csv_path


def _sequential_columns(stages):
    """Column list for the per-model sequential table (Phase 2)."""
    other = list(stages[1:])
    return (["op_type", "baseline_ms"]
            + [f"{st}_ms" for st in other]
            + [f"{st}_factor_vs_baseline" for st in other]
            + [f"{st}_factor_vs_previous_stage" for st in other])


def build_sequential_latency_table(model_name, stages, output_dir):
    """Write results/.../<model>/op_latency_sequential.csv (Phase 2).

    The sequential per-op latency table: per op, the mean_ms in EVERY stage (number or
    explicit sentinel — never blank), plus TWO factor families per non-baseline stage:
      * <stage>_factor_vs_baseline       = baseline_ms / stage_ms  (cumulative speedup)
      * <stage>_factor_vs_previous_stage = prev_stage_ms / stage_ms (what THIS stage
                                           added on top of the one before it)
    Rows: the synthesized Conv_total headline first, then baseline ops by baseline_ms
    descending. `stages` is the model's in-order stage list (stages[0] = baseline).
    """
    out_dir = Path(output_dir)
    stage_ops, gran = _stage_tables(stages, out_dir)
    baseline = stages[0]
    conv_bn_idx = stages.index("conv_bn_fusion") if "conv_bn_fusion" in stages else None

    cols = _sequential_columns(stages)
    rows = []
    for op in [CONV_TOTAL] + _op_universe(stages, stage_ops):
        ms_row = _resolve_row_ms(op, stages, stage_ops, gran, conv_bn_idx)
        base_ms = ms_row[baseline]
        row = {"op_type": op, "baseline_ms": base_ms}
        for i in range(1, len(stages)):
            st, prev = stages[i], stages[i - 1]
            row[f"{st}_ms"] = ms_row[st]
            row[f"{st}_factor_vs_baseline"] = _factor(base_ms, ms_row[st])
            row[f"{st}_factor_vs_previous_stage"] = _factor(ms_row[prev], ms_row[st])
        rows.append(row)

    csv_path = out_dir / "op_latency_sequential.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  [stage_profiler] wrote {csv_path}  ({len(rows)} op rows incl. {CONV_TOTAL})")
    return csv_path


def build_cross_model_sequential_table(model_stage_names, results_dir, out_path,
                                       canonical_stages):
    """Stack every model's sequential table into op_latency_sequential_ALL.csv (Phase 2).

    Uniform schema across models: a leading `model` column then the CANONICAL stage
    columns (the union of all models' stages, in pipeline order). A stage a model never
    runs gets the `stage_not_in_pipeline` sentinel in its ms / factor columns; the
    vs_previous factor for a stage compares against that MODEL's own preceding stage (so
    it stays "what this stage added" for that model, even though the column is canonical).

    model_stage_names: {model: [ordered stage list]}; results_dir: dir holding each
    <model>/stage_ops/. Returns out_path.
    """
    results_dir = Path(results_dir)
    other_canon = list(canonical_stages[1:])
    cols = (["model", "op_type", "baseline_ms"]
            + [f"{st}_ms" for st in other_canon]
            + [f"{st}_factor_vs_baseline" for st in other_canon]
            + [f"{st}_factor_vs_previous_stage" for st in other_canon])

    all_rows = []
    for model, mstages in model_stage_names.items():
        stage_ops, gran = _stage_tables(mstages, results_dir / model)
        conv_bn_idx = mstages.index("conv_bn_fusion") if "conv_bn_fusion" in mstages else None
        baseline = mstages[0]
        prev_of = {mstages[i]: mstages[i - 1] for i in range(1, len(mstages))}
        for op in [CONV_TOTAL] + _op_universe(mstages, stage_ops):
            ms_row = _resolve_row_ms(op, mstages, stage_ops, gran, conv_bn_idx)
            base_ms = ms_row[baseline]
            row = {"model": model, "op_type": op, "baseline_ms": base_ms}
            for st in other_canon:
                if st in mstages:
                    row[f"{st}_ms"] = ms_row[st]
                    row[f"{st}_factor_vs_baseline"] = _factor(base_ms, ms_row[st])
                    row[f"{st}_factor_vs_previous_stage"] = _factor(ms_row[prev_of[st]], ms_row[st])
                else:
                    row[f"{st}_ms"] = SENT_NOT_IN_PIPELINE
                    row[f"{st}_factor_vs_baseline"] = SENT_NOT_IN_PIPELINE
                    row[f"{st}_factor_vs_previous_stage"] = SENT_NOT_IN_PIPELINE
            all_rows.append(row)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"  [stage_profiler] wrote {out_path}  ({len(all_rows)} rows, "
          f"{len(model_stage_names)} models)")
    return out_path
