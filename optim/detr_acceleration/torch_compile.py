"""torch.compile - DETR accel technique #4.

Part 1 finding (the lever's justification): at batch-size 1 on a T4 the DETR
family is kernel-launch-bound - many small CUDA kernels, each with launch +
Python dispatch overhead, on an otherwise idle GPU. torch.compile with
mode="reduce-overhead" fuses kernels and captures CUDA graphs to collapse that
launch overhead, which is exactly the bottleneck this targets.

  - fullgraph=False: HF DETR models have graph breaks (Python control flow,
    data-dependent ops); tolerate them and run partial graphs instead of erroring.
  - dynamic=False: the benchmark input is static 640x640 bs=1, so specialise.
  - The FIRST call compiles (tens of seconds); the Part 1 protocol's 50-iter
    warmup absorbs it, so the timed 1000 iters measure the warm/compiled path.

torch.compile is numerically near-equivalent but inductor may reorder fp ops, so
there is no exact-equivalence assert (unlike conv+BN fold); correctness is
checked downstream via mAP (accept <= 0.3 drop, flag larger).
"""
from __future__ import annotations


def compile_model(model, *, mode: str = "reduce-overhead",
                  fullgraph: bool = False, dynamic: bool = False):
    """Return torch.compile(model, ...) with the DETR-tuned defaults.

    Returns the OptimizedModule, which is callable exactly like `model` - so
    utils.loop_bench.benchmark_inference and the profiler consume it unchanged.
    """
    import torch

    return torch.compile(model, mode=mode, fullgraph=fullgraph, dynamic=dynamic)
