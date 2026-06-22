"""Automatic Mixed Precision (AMP / FP16) inference wrapper.

Elementary brick being changed
------------------------------
`torch.autocast("cuda", dtype=float16)` does NOT change the model's stored
weights (they stay FP32). Instead, for the duration of the `with` block it
intercepts each eligible op and runs it in FP16. On the T4 (Turing, compute 7.5)
the FP16 path of a convolution / matmul dispatches to the **Tensor Cores**, which
do 4x4 FP16 matrix-multiply-accumulate in one instruction — roughly 2-3x the
FP32 throughput for the compute-bound conv kernels that dominate these models.

What autocast does per op type (the T4 "cast policy")
-----------------------------------------------------
- Conv2d        -> FP16   (Tensor Cores; this is where the speedup comes from)
- Linear / matmul -> FP16 (Tensor Cores)
- SiLU / ReLU / elementwise -> follow input dtype (FP16 here; cheap, memory-bound)
- BatchNorm2d   -> kept in FP32 (reductions over the channel need FP32 accumulation
                   for numerical stability; autocast deliberately excludes it)
- softmax / layernorm / sum / mean (reductions) -> FP32 (stability)
So the heavy matmul/conv work moves to Tensor Cores while the numerically
sensitive reductions stay FP32 — that is why FP16 AMP is (near) accuracy-neutral
for detection mAP.

Interaction with Conv+BN fusion
-------------------------------
If the model was already Conv+BN-folded, there is no BatchNorm left; the folded
conv simply runs in FP16. Folding first then AMP is the intended order.

Contract with the benchmark harness
------------------------------------
`utils.loop_bench.benchmark_inference` and `utils.coco_eval.evaluate_map` both do
`next(model.parameters()).device`, `model.eval()`, and call `model(x)` with a
single FP32 tensor. This wrapper is a real `nn.Module` with the wrapped model as
a child, so:
  * `.parameters()` / `.eval()` transparently forward to the inner model,
  * the input arrives FP32 and stays FP32 at the boundary,
  * autocast handles the FP16 casting *internally*,
  * the output is cast back to FP32 before return, so every downstream adapter
    (NMS, de-letterbox) sees the same dtypes as the FP32 baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _to_float32(obj):
    """Recursively cast every Tensor in `obj` back to float32, preserving the
    container structure.

    The YOLO families return heterogeneous outputs and we must not change their
    shape/structure, only the dtype of the tensors inside:
      * YOLOX     -> a single Tensor (B, n_anchors, 85)
      * YOLOv7    -> a tuple (inference_tensor, [training_feature_tensors])
      * DAMO-YOLO -> a tuple (cls_scores, bbox_preds) OR a list of BoxList objects
    Non-tensor leaves (e.g. BoxList) are returned untouched — calling `.float()`
    on them would crash.
    """
    if isinstance(obj, torch.Tensor):
        return obj.float()
    if isinstance(obj, (list, tuple)):
        cast = [_to_float32(o) for o in obj]
        return type(obj)(cast) if not isinstance(obj, tuple) else tuple(cast)
    if isinstance(obj, dict):
        return {k: _to_float32(v) for k, v in obj.items()}
    return obj  # BoxList / None / anything else: leave as-is


class AMPWrapper(nn.Module):
    """Run `model`'s forward under CUDA autocast(FP16), return FP32 outputs.

    Parameters
    ----------
    model : nn.Module
        Any already-loaded (and optionally Conv+BN-fused) detector. Stays FP32.
    dtype : torch.dtype
        Autocast compute dtype. FP16 on T4 (bfloat16 has no Tensor-Core path on
        Turing, so float16 is the right choice here).
    """

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.model = model          # registered as a child -> .parameters()/.eval() forward
        self.dtype = dtype

    def forward(self, x: torch.Tensor):
        # x stays FP32 at the boundary; autocast decides per-op what runs in FP16.
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            out = self.model(x)
        # Cast tensors back to FP32 so postprocessing (NMS, decode) is dtype-stable
        # and bit-comparable to the FP32 pipeline.
        return _to_float32(out)


if __name__ == "__main__":
    # Bench bare vs AMP-wrapped YOLOX-m and print the speedup.
    import torch

    from models.yolo_x_v7_damo.yolox_m.load import load_model
    from utils.loop_bench import benchmark_inference

    model = load_model()
    device = next(model.parameters()).device
    x = torch.randn(1, 3, 640, 640, device=device)

    base = benchmark_inference(model, x, n_warmup=50, n_iters=300)
    amp = benchmark_inference(AMPWrapper(model), x, n_warmup=50, n_iters=300)

    print(f"FP32  mean: {base['mean_ms']:.3f} ms  ({base['fps']:.1f} FPS)")
    print(f"AMP16 mean: {amp['mean_ms']:.3f} ms  ({amp['fps']:.1f} FPS)")
    print(f"speedup: {base['mean_ms'] / amp['mean_ms']:.2f}x")
