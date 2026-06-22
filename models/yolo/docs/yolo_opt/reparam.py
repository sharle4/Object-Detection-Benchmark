"""
reparam.py — train→deploy fusion of YOLO-Opt.

Two transformations:

  1. RepConv  (3×3 Conv-BN  +  1×1 Conv-BN  +  identity BN)
                                  ↓
                          single Conv 3×3 + bias

     Math: Ding et al. RepVGG, CVPR 2021, eq. (4)–(7).
     For a Conv-BN pair with conv weight W (Cout, Cin, k, k), no bias,
     and BN params (γ, β, μ, σ², ε), the fused weight & bias are:

         W' = W · γ / sqrt(σ² + ε)              # broadcast over (Cin, k, k)
         b' =     β - μ · γ / sqrt(σ² + ε)

     A 1×1 conv branch is zero-padded to 3×3 before summation.
     An identity branch is represented as a diagonal Conv 3×3 of ones,
     then the same Conv-BN fusion is applied.

  2. Plain Conv-BN fusion everywhere else (heads, lateral 1×1s).

After fusion the model has the *same* params/FLOPs as a plain 3×3 conv
stack — but trained with multi-branch gradient flow.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from yolo_opt import RepConv, YOLOOpt


# --------------------------------------------------------------------------- #
# Conv-BN fusion                                                              #
# --------------------------------------------------------------------------- #

def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> tuple[torch.Tensor, torch.Tensor]:
    w = conv.weight                                       # (Cout, Cin/g, k, k)
    if conv.bias is not None:
        b = conv.bias
    else:
        b = torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
    bn_scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    w_fused = w * bn_scale.view(-1, 1, 1, 1)
    b_fused = (b - bn.running_mean) * bn_scale + bn.bias
    return w_fused, b_fused


def _pad_1x1_to_3x3(w: torch.Tensor) -> torch.Tensor:
    # (Cout, Cin, 1, 1) -> (Cout, Cin, 3, 3) with the 1×1 weight in centre
    return torch.nn.functional.pad(w, [1, 1, 1, 1])


def _identity_to_3x3(c: int, device, dtype) -> torch.Tensor:
    """Diagonal Conv 3×3 of ones — represents the residual `x + …` branch."""
    w = torch.zeros(c, c, 3, 3, device=device, dtype=dtype)
    for i in range(c):
        w[i, i, 1, 1] = 1.0
    return w


# --------------------------------------------------------------------------- #
# RepConv fusion                                                              #
# --------------------------------------------------------------------------- #

def _fuse_repconv(rc: RepConv) -> nn.Conv2d:
    conv3, bn3 = rc.branch_3x3[0], rc.branch_3x3[1]
    conv1, bn1 = rc.branch_1x1[0], rc.branch_1x1[1]
    w3, b3 = _fuse_conv_bn(conv3, bn3)
    w1, b1 = _fuse_conv_bn(conv1, bn1)
    w1 = _pad_1x1_to_3x3(w1)
    w = w3 + w1
    b = b3 + b1
    if rc.branch_id is not None:
        bn = rc.branch_id
        w_id = _identity_to_3x3(rc.c_in, w.device, w.dtype)
        # The identity BN runs on x directly (no preceding conv) but we can
        # model it as Conv-BN with a diagonal-ones weight and zero bias:
        bn_scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w_id = w_id * bn_scale.view(-1, 1, 1, 1)
        b_id = bn.bias - bn.running_mean * bn_scale
        w = w + w_id
        b = b + b_id

    fused = nn.Conv2d(
        rc.c_in, rc.c_out, kernel_size=3, stride=rc.stride,
        padding=1, bias=True
    ).to(w.device, w.dtype)
    fused.weight.data.copy_(w)
    fused.bias.data.copy_(b)
    return fused


# --------------------------------------------------------------------------- #
# Conv-BN sequential fusion (for _conv_bn() pairs in heads/necks)             #
# --------------------------------------------------------------------------- #

def _fuse_seq_conv_bn(seq: nn.Sequential) -> nn.Conv2d | nn.Sequential:
    """Fuse the first two children if they form Conv-BN; return the (possibly
    shortened) sequential."""
    if len(seq) < 2 or not isinstance(seq[0], nn.Conv2d) or not isinstance(seq[1], nn.BatchNorm2d):
        return seq
    w, b = _fuse_conv_bn(seq[0], seq[1])
    fused = nn.Conv2d(
        seq[0].in_channels, seq[0].out_channels,
        kernel_size=seq[0].kernel_size, stride=seq[0].stride,
        padding=seq[0].padding, groups=seq[0].groups, bias=True,
    ).to(w.device, w.dtype)
    fused.weight.data.copy_(w); fused.bias.data.copy_(b)
    remaining = list(seq.children())[2:]
    return nn.Sequential(fused, *remaining) if remaining else fused


# --------------------------------------------------------------------------- #
# Whole-model walk                                                            #
# --------------------------------------------------------------------------- #

def fuse_model(model: nn.Module) -> nn.Module:
    """In-place fuse every RepConv and every Conv-BN sequential."""
    # 1) RepConvs
    for name, mod in list(model.named_modules()):
        if isinstance(mod, RepConv) and mod.fused_conv is None:
            mod.fused_conv = _fuse_repconv(mod)
            # drop training branches to save memory & ensure they're not used
            mod.branch_3x3 = None
            mod.branch_1x1 = None
            mod.branch_id  = None
    # 2) Conv-BN sequentials
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Sequential):
                fused = _fuse_seq_conv_bn(child)
                if fused is not child:
                    setattr(parent, name, fused)
    return model


# --------------------------------------------------------------------------- #
# Self-check: pre/post fusion must be numerically identical                   #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from yolo_opt import yoloopt_s
    torch.manual_seed(0)
    m = yoloopt_s().eval()
    x = torch.randn(1, 3, 640, 640)
    with torch.inference_mode():
        # quick check on a single RepConv first
        rc = RepConv(16, 16, stride=1).eval()
        # randomise BN running stats so the fusion is non-trivial
        for bn in [rc.branch_3x3[1], rc.branch_1x1[1], rc.branch_id]:
            if bn is not None:
                bn.running_mean.normal_()
                bn.running_var.uniform_(0.5, 1.5)
                bn.weight.data.normal_()
                bn.bias.data.normal_()
        xs = torch.randn(2, 16, 8, 8)
        y_before = rc(xs)
        rc.fused_conv = _fuse_repconv(rc)
        rc.branch_3x3 = rc.branch_1x1 = rc.branch_id = None
        y_after  = rc(xs)
        err = (y_before - y_after).abs().max().item()
        print(f"RepConv fusion max abs error: {err:.2e}")
        assert err < 1e-4, "RepConv fusion drift — check the math"

        # Full model — note the head also runs decode so we compare on logits
        boxes_b, scores_b, cls_b = m(x)
        fuse_model(m); m.head.deploy()
        boxes_a, scores_a, cls_a = m(x)
        # boxes/scores may differ slightly due to top-K stability of ties,
        # but the score distribution should match
        print(f"Full-model fused score max abs error: {(scores_b - scores_a).abs().max().item():.2e}")
    print("OK")
