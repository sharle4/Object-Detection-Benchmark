"""Conv + BatchNorm folding (a.k.a. "BN fusion") for inference.

Elementary brick being changed
------------------------------
In a trained CNN the canonical block is  Conv2d -> BatchNorm2d -> activation.
At inference time BatchNorm is a *fixed* affine map (it uses the running
statistics, not the batch statistics), so the two linear ops Conv and BN can be
collapsed into a single Conv2d that produces bit-for-bit (up to float rounding)
the same output.

The math (per output channel c)
-------------------------------
BatchNorm in eval mode computes, for the conv output y:

    bn(y) = gamma_c * (y - mean_c) / sqrt(var_c + eps) + beta_c

and the conv computes  y = W_c * x + b_c. Substituting and regrouping gives a
single convolution with

    scale_c   = gamma_c / sqrt(var_c + eps)
    W_fused_c = scale_c * W_c                          (scales each output filter)
    b_fused_c = scale_c * (b_c - mean_c) + beta_c      (folds shift into the bias)

So one `cudnn_convolution` kernel replaces the previous
`cudnn_convolution` + `cudnn_batch_norm` pair.

Which kernels this affects
--------------------------
- `cudnn_batch_norm` (the #2 kernel in every YOLOX / DAMO-YOLO profile) is
  *eliminated* — the BN module becomes nn.Identity().
- `cudnn_convolution` (the #1 kernel everywhere) keeps the same shape/FLOPs but
  now carries the folded weight and bias. No extra cost, one fewer kernel launch
  and one fewer full-tensor read/write of the feature map per block.

Library used
------------
`torch.nn.utils.fusion.fuse_conv_bn_eval(conv, bn)` — the official PyTorch
implementation of the algebra above. We do NOT reimplement the folding by hand;
we only locate the (Conv2d, BatchNorm2d) pairs and swap modules in the tree.

Caveats
-------
- Eval-mode only. Folding the *running* stats is what makes BN a fixed affine
  map; doing this on a training-mode module would bake in stale statistics.
  `load_model()` already returns models in eval mode, but we guard for it.
- We fuse a pair only when the Conv2d is *immediately followed* by a
  BatchNorm2d among the same parent's children. In the YOLO families the BN
  always directly consumes its Conv (e.g. YOLOX `BaseConv(conv, bn, act)`), so
  this is exactly the dataflow-correct set of pairs. Residual / multi-consumer
  topologies that route a conv into several BNs are intentionally skipped.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def _consecutive_conv_bn_pairs(model: nn.Module):
    """Yield (parent, conv_name, conv, bn_name, bn) for every Conv2d directly
    followed by a BatchNorm2d in the same parent's ordered child list.

    We snapshot the module list first (`list(model.modules())`) so that mutating
    children while we walk does not disturb the traversal.
    """
    for parent in list(model.modules()):
        children = list(parent.named_children())
        for (name1, child1), (name2, child2) in zip(children, children[1:]):
            if isinstance(child1, nn.Conv2d) and isinstance(child2, nn.BatchNorm2d):
                yield parent, name1, child1, name2, child2


def count_fused_pairs(model: nn.Module) -> int:
    """Return how many (Conv2d -> BatchNorm2d) pairs *would be* fused.

    Call this BEFORE `fuse_conv_bn()` to get the `n_pairs_fused` number for the
    report (after fusion every BN is an Identity, so the count would read 0).
    """
    return sum(1 for _ in _consecutive_conv_bn_pairs(model))


def fuse_conv_bn(model: nn.Module) -> nn.Module:
    """Fold every Conv2d+BatchNorm2d pair in `model` into a single Conv2d.

    Mutates `model` IN PLACE (each BN becomes nn.Identity, each Conv gets the
    folded weight/bias) and also returns it, so both call styles work:

        fuse_conv_bn(model)            # in place
        model = fuse_conv_bn(model)    # functional

    The returned model is numerically equivalent (up to float32 rounding) to the
    original but executes one fewer kernel per fused block.
    """
    if model.training:
        # Folding uses BN running stats, which are only meaningful in eval mode.
        # Be loud but non-fatal: a caller who forgot .eval() gets a clear signal.
        print("WARNING: fuse_conv_bn() called on a training-mode model; "
              "forcing model.eval() so BN running stats are used.")
        model.eval()

    # Materialize the pairs first; we edit the tree as we go.
    for parent, conv_name, conv, bn_name, bn in list(_consecutive_conv_bn_pairs(model)):
        fused_conv = fuse_conv_bn_eval(conv, bn)   # official PyTorch algebra
        setattr(parent, conv_name, fused_conv)     # Conv now carries folded W, b
        setattr(parent, bn_name, nn.Identity())    # BN kernel removed from graph
    return model


if __name__ == "__main__":
    # Smoke check on YOLOX-m: count pairs, fuse, confirm the BN kernels are gone
    # and the forward output shape is unchanged.
    import torch

    from models.yolo_x_v7_damo.yolox_m.load import load_model

    model = load_model()
    device = next(model.parameters()).device

    n_before = count_fused_pairs(model)
    n_bn_before = sum(1 for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    print(f"fuseable Conv+BN pairs (before): {n_before}")
    print(f"BatchNorm2d modules    (before): {n_bn_before}")

    x = torch.randn(1, 3, 640, 640, device=device)
    with torch.inference_mode():
        out_before = model(x)

    fuse_conv_bn(model)

    n_after = count_fused_pairs(model)
    n_bn_after = sum(1 for m in model.modules()
                     if isinstance(m, nn.BatchNorm2d) and not isinstance(m, nn.Identity))
    print(f"fuseable Conv+BN pairs (after):  {n_after}   (expected 0)")
    print(f"live BatchNorm2d        (after): {n_bn_after}   (expected 0)")

    with torch.inference_mode():
        out_after = model(x)

    def _shape(o):
        return tuple(o.shape) if isinstance(o, torch.Tensor) else type(o).__name__

    print(f"output shape before: {_shape(out_before)}")
    print(f"output shape after:  {_shape(out_after)}")
    if isinstance(out_before, torch.Tensor) and isinstance(out_after, torch.Tensor):
        max_abs_diff = (out_before.float() - out_after.float()).abs().max().item()
        print(f"max |Δ| baseline vs fused: {max_abs_diff:.3e}  (should be ~1e-3 or less)")
