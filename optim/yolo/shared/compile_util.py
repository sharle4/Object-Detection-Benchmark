"""Shared torch.compile helper — one uniform compile path for every YOLO model.

Why a shared helper
-------------------
The benchmark must be *cross-model comparable*: every model has to go through the
exact same torch.compile logic so a "torch.compile" row in one model's JSON means
the same thing as in another's. This mirrors Ultralytics' own `attempt_compile`
(ultralytics/utils/torch_utils.py): `torch.compile(model, mode=…, backend="inductor")`
with a dummy-tensor warmup and a try/except that falls back to the uncompiled model.

The elementary brick torch.compile changes — and why `mode` matters
-------------------------------------------------------------------
TorchInductor traces the forward into an FX graph and codegens Triton kernels. The
`mode` selects WHICH elementary brick is actually changed, and we must report it:

  * mode="reduce-overhead"  -> Inductor op-fusion **plus** CUDA Graphs. The fused
        Triton kernels are captured into a CUDA graph and replayed with ONE CPU
        submission, so the per-kernel CPU *launch overhead* (the dominant cost at
        batch=1) collapses. This is the only mode that helps a flat nn.Sequential
        deploy graph (e.g. YOLOv7), where there is little to fuse but a lot of
        launch overhead to remove. BUT CUDA Graphs require fully static shapes and
        no data-dependent control flow — exactly what YOLOv7's anchor decode and
        DAMO's in-forward NMS historically break — so this mode can fail to capture.
  * mode="default"          -> Inductor op-fusion ONLY (adjacent elementwise ops
        SiLU/add_/concat/slice -> one Triton kernel: fewer launches, fewer memory
        round-trips for the feature maps). No CUDA graphs, so the launch overhead
        remains. This is the fallback that still exercises Inductor when the
        CUDA-graph path of reduce-overhead cannot capture the graph.
  * eager fallback          -> torch.compile could not trace/compile the graph at
        all; the eager model is kept unchanged (no elementary op changed).

`attempt_compile` tries the modes in order and REPORTS which one actually landed
(`mode_used`) so the elementary-brick write-up can distinguish the launch-overhead
collapse (reduce-overhead) from the op-fusion path (default) from no-op (eager).

NOT exported via shared/__init__.py
------------------------------------
`shared/__init__.py` is part of the frozen contract and is not modified; this
helper is imported directly, exactly like `tensorrt_wrapper`:

    from optim.yolo.shared.compile_util import attempt_compile, compile_stage_meta
"""
from __future__ import annotations

import torch

from utils.loop_bench import benchmark_inference

# Default fallback chain. reduce-overhead first (launch-overhead collapse, the big
# win at batch=1), then default (Inductor fusion only) when CUDA-graph capture
# can't handle the graph, then eager.
DEFAULT_MODES = ("reduce-overhead", "default")

# Per-mode metadata for the output JSON. Keeps the "what & why" identical across
# all six models so the rows are directly comparable.
_MODE_META = {
    "reduce-overhead": {
        "opt_applied": "torch.compile(mode='reduce-overhead', backend='inductor')",
        "elementary_op_changed": (
            "TorchInductor fuses adjacent elementwise ops into Triton kernels AND "
            "captures the fused launch sequence in a CUDA Graph -> per-kernel CPU "
            "launch overhead collapses to a single graph replay (Inductor fusion + "
            "automatic CUDA Graphs)"
        ),
    },
    "default": {
        "opt_applied": "torch.compile(mode='default', backend='inductor')",
        "elementary_op_changed": (
            "TorchInductor fuses adjacent elementwise ops (SiLU, add_, concat, "
            "slice) into single Triton kernels -> fewer kernel launches + fewer "
            "feature-map memory round-trips; NO CUDA graphs (reduce-overhead could "
            "not capture this graph), so per-kernel CPU launch overhead remains"
        ),
    },
    "eager_fallback": {
        "opt_applied": "torch.compile (FAILED, eager model kept)",
        "elementary_op_changed": (
            "torch.compile could not trace/compile this graph in any mode; eager "
            "model kept unchanged (no elementary op changed)"
        ),
    },
}


def attempt_compile(model, x, *, modes=DEFAULT_MODES, n_warmup=50, n_iters=1000):
    """Compile `model` with TorchInductor, trying `modes` in order; benchmark each.

    torch.compile is lazy: a mode that cannot trace the graph fails on the FIRST
    forward, which happens inside `benchmark_inference`'s warmup. So we wrap the
    whole compile+bench together and, on ANY exception, reset Dynamo and try the
    next mode. If every mode fails we benchmark the eager model and report why.

    Parameters
    ----------
    model : nn.Module
        The model to compile (already AMP-wrapped / fused, per the per-model pipeline).
    x : torch.Tensor
        The protocol input (1, 3, 640, 640) — also the warmup/timing tensor.
    modes : tuple[str, ...]
        torch.compile modes to try, in priority order. Default: reduce-overhead -> default.
    n_warmup, n_iters : int
        Forwarded to benchmark_inference; the warmup absorbs the one-time compile.

    Returns
    -------
    (handle, lat, mode_used, fallback_reason)
        handle         : the compiled module (or the eager `model` if all modes failed)
        lat            : the benchmark_inference dict for `handle`
        mode_used      : the mode that succeeded, or "eager_fallback"
        fallback_reason: None on a clean reduce-overhead success; otherwise the repr
                         of the last failure (so the JSON records WHY we fell back).
    """
    last_reason = None
    for mode in modes:
        try:
            handle = torch.compile(model, mode=mode, backend="inductor")
            lat = benchmark_inference(handle, x, n_warmup=n_warmup, n_iters=n_iters)
            print(f"  torch.compile(mode={mode}) OK")
            return handle, lat, mode, last_reason
        except Exception as e:  # noqa: BLE001 — never abort the pipeline
            last_reason = f"mode={mode}: {e!r}"
            print(f"  torch.compile(mode={mode}) failed: {e!r}")
            # Clear the failed compilation so the next mode starts clean.
            try:
                torch._dynamo.reset()
            except Exception:  # noqa: BLE001
                pass
    # Every mode failed: keep the eager model so the pipeline still produces a row.
    lat = benchmark_inference(model, x, n_warmup=n_warmup, n_iters=n_iters)
    return model, lat, "eager_fallback", last_reason


def compile_stage_meta(mode_used: str, fallback_reason) -> dict:
    """Build the JSON fields for a torch_compile stage from `attempt_compile`'s result.

    Returns a dict ready to splat into each optimize.py's `_stage(...)` call:
      opt_applied, elementary_op_changed  -> positional stage description
      compile_mode                        -> reduce-overhead / default / eager_fallback
      compile_fallback_reason             -> why reduce-overhead didn't land (or None)
    """
    meta = _MODE_META.get(mode_used, _MODE_META["eager_fallback"])
    return {
        "opt_applied": meta["opt_applied"],
        "elementary_op_changed": meta["elementary_op_changed"],
        "compile_mode": mode_used,
        "compile_fallback_reason": fallback_reason,
    }
