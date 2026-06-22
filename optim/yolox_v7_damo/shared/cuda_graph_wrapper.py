"""CUDA Graph capture/replay wrapper — kills per-kernel CPU launch overhead.

The overhead being addressed
----------------------------
At batch=1 each forward pass launches *many* small CUDA kernels (one per conv,
BN, activation, ...). Every launch is a separate CPU-side call into the CUDA
driver (queue a kernel, push arguments). When the GPU kernels are individually
tiny — exactly the batch=1 regime — the CPU cannot enqueue work fast enough and
the GPU sits idle between kernels. That idle time is the "CPU launch overhead"
the profiler measured at ~22% for YOLOX-m (and ~33% for DAMO-YOLO).

What a CUDA Graph does
----------------------
`torch.cuda.CUDAGraph` records the entire sequence of kernel launches of one
forward pass into a single GPU-side graph object. `graph.replay()` then re-issues
*all* of those kernels with one CPU call instead of hundreds. The per-kernel
Python / driver launch cost collapses to a single submission, so the GPU is fed
back-to-back. Nothing about the math changes — the same kernels run in the same
order; only the launch mechanism changes.

Why it helps most exactly where YOLOX-m hurts
---------------------------------------------
The relative win scales with the launch-overhead fraction: YOLOX-m at 22% has
the most to gain, which is why the spec applies CUDA Graphs only there. Models
that are already ~99% GPU-compute (YOLOv7) would see little benefit.

Capture protocol (follows the PyTorch CUDA Graphs docs)
-------------------------------------------------------
1. Allocate a *static* input buffer; all real inputs are copied into it.
2. Warm up the model a few times on a side stream — this lets cuDNN's autotuner
   pick kernels and lets lazy allocations happen *before* capture (a CUDA Graph
   cannot allocate new memory during replay).
3. Capture one forward into the graph under `torch.cuda.graph(g)`; the output it
   produces becomes the *static* output buffer that replay writes into.
4. `forward(x)`: copy x -> static_input, `g.replay()`, return a clone of
   static_output (clone, because the next replay overwrites the buffer in place).

Hard limitation
---------------
The graph is fixed: the input shape must never change (here always
(1, 3, 640, 640) — the letterboxed protocol input), and any data-dependent
control flow in the model breaks capture. Capture is wrapped in try/except so a
model that cannot be captured fails with an explicit, actionable message instead
of a cryptic CUDA error.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _clone_output(obj):
    """Clone every Tensor leaf so the caller keeps a copy that the next replay
    won't overwrite. Preserves container structure (tuple/list/dict)."""
    if isinstance(obj, torch.Tensor):
        return obj.clone()
    if isinstance(obj, (list, tuple)):
        cloned = [_clone_output(o) for o in obj]
        return tuple(cloned) if isinstance(obj, tuple) else cloned
    if isinstance(obj, dict):
        return {k: _clone_output(v) for k, v in obj.items()}
    return obj


class CUDAGraphWrapper(nn.Module):
    """Capture `model`'s forward on construction; replay it on every call.

    Parameters
    ----------
    model : nn.Module
        The model to capture. For YOLOX-m this is the Conv+BN-fused, AMP-wrapped
        model — so the captured graph already includes the FP16 autocast kernels.
    example_input : torch.Tensor
        A representative input (1, 3, 640, 640). Defines the static input shape;
        every later call must match it.
    n_warmup : int
        Forward passes run before capture so the autotuner settles and all lazy
        allocations happen outside the graph.
    """

    def __init__(self, model: nn.Module, example_input: torch.Tensor, n_warmup: int = 3):
        super().__init__()
        self.model = model
        device = next(model.parameters()).device

        # Static input buffer the graph reads from. Real inputs are copied here.
        self.static_input = example_input.detach().clone().to(device)

        # --- 1) Side-stream warmup -------------------------------------------
        # Capture must NOT see first-time autotuner work or one-off allocations.
        # The docs require warming up on a *separate* stream, then rejoining.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            with torch.no_grad():
                for _ in range(n_warmup):
                    _ = self.model(self.static_input)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # --- 2) Capture -------------------------------------------------------
        self.graph = torch.cuda.CUDAGraph()
        try:
            with torch.no_grad():
                with torch.cuda.graph(self.graph):
                    # The output produced here is the static output buffer that
                    # every replay() writes into.
                    self.static_output = self.model(self.static_input)
        except Exception as e:  # noqa: BLE001 — re-raise with a usable message
            raise RuntimeError(
                "CUDA Graph capture failed for this model. The most common "
                "causes are (a) data-dependent control flow / dynamic shapes in "
                "the forward pass, or (b) an op that allocates new GPU memory "
                "during the captured region. CUDA Graphs require a fully static "
                f"launch sequence. Original error: {e!r}"
            ) from e

    def forward(self, x: torch.Tensor):
        # Feed the new input into the captured buffer (same shape guaranteed).
        self.static_input.copy_(x)
        # One CPU call re-issues the whole captured kernel sequence.
        self.graph.replay()
        # Return a private copy; the buffer is reused on the next replay.
        return _clone_output(self.static_output)


if __name__ == "__main__":
    # Only YOLOX-m here (highest CPU launch overhead -> biggest expected win).
    import torch

    from models.yolo_x_v7_damo.yolox_m.load import load_model
    from utils.loop_bench import benchmark_inference

    model = load_model()
    device = next(model.parameters()).device
    x = torch.randn(1, 3, 640, 640, device=device)

    base = benchmark_inference(model, x, n_warmup=50, n_iters=300)
    graphed = CUDAGraphWrapper(model, x)
    graph = benchmark_inference(graphed, x, n_warmup=50, n_iters=300)

    print(f"bare    mean: {base['mean_ms']:.3f} ms  ({base['fps']:.1f} FPS)")
    print(f"graphed mean: {graph['mean_ms']:.3f} ms  ({graph['fps']:.1f} FPS)")
    print(f"speedup: {base['mean_ms'] / graph['mean_ms']:.2f}x")
    print("(the gain here is the eliminated per-kernel CPU launch overhead)")
