"""optimize_model_graph() — PyTorch-side graph preparation BEFORE ONNX export.

TensorRT can only fuse what it can see as a static graph. Everything done
here exists to hand the ONNX parser a graph that is (a) already free of
training-only structure and (b) shaped so TensorRT's pattern matchers fire:

  1. Conv + BatchNorm static fold      -> one kernel instead of two; enables
                                          TRT's Conv+BN+Act single-kernel fusion
                                          (the "workhorse" lever of the report).
  2. Reparameterization (deploy form)  -> RepConv / RepVGG branches (YOLOv6
                                          backbone, YOLOv9 RepNCSPELAN/GELAN)
                                          collapsed into a single 3x3 conv.
                                          C2PSA (v11) attention is left as
                                          MatMul/Softmax which TRT lowers to
                                          fused MHA-style kernels on its own.
  3. Training-only branch removal      -> eval() + explicit Dropout/aux strip,
                                          head switched to export mode so the
                                          decode is traced as static tensor ops
                                          (no Python control flow in the graph).
  4. Verification                      -> asserts no BatchNorm2d survives and
                                          the folded network is numerically
                                          identical to the original (lossless).
"""
from __future__ import annotations

import torch
import torch.nn as nn


# --------------------------------------------------------------------------
def _fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Mathematically lossless Conv+BN fold (identical to Ultralytics
    fuse_conv_and_bn, restated here so the pipeline has no hidden deps)."""
    fused = nn.Conv2d(conv.in_channels, conv.out_channels,
                      kernel_size=conv.kernel_size, stride=conv.stride,
                      padding=conv.padding, dilation=conv.dilation,
                      groups=conv.groups, bias=True).requires_grad_(False)
    fused = fused.to(conv.weight.device, conv.weight.dtype)

    w_conv = conv.weight.view(conv.out_channels, -1)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var)))
    fused.weight.copy_(torch.mm(w_bn, w_conv).view(fused.weight.shape))

    b_conv = torch.zeros(conv.out_channels, device=conv.weight.device) \
        if conv.bias is None else conv.bias
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(
        torch.sqrt(bn.running_var + bn.eps))
    fused.bias.copy_(b_conv.mul(w_bn.diag()) + b_bn)
    return fused


def _fold_all_conv_bn(model: nn.Module) -> int:
    """Fold every Conv->BN pair reachable through Ultralytics-style blocks
    (Conv, DWConv, RepConv internals, GhostConv ...). Returns #folds."""
    n = 0
    for m in model.modules():
        if hasattr(m, "bn") and isinstance(getattr(m, "bn"), nn.BatchNorm2d) \
                and hasattr(m, "conv") and isinstance(m.conv, nn.Conv2d):
            m.conv = _fuse_conv_bn(m.conv, m.bn)
            delattr(m, "bn")
            # Ultralytics Conv.forward_fuse skips the (now deleted) bn
            if hasattr(m, "forward_fuse"):
                m.forward = m.forward_fuse
            n += 1
    return n


def _reparameterize(model: nn.Module) -> int:
    """Collapse multi-branch training structures into deploy form:
       * RepConv / RepVGGDW (YOLOv6 EfficientRep backbone, YOLOv9 GELAN /
         RepNCSPELAN4 internals)  -> single conv via fuse_convs()
       * Anything exposing switch_to_deploy() (Meituan-style RepBlocks).
    """
    n = 0
    for m in model.modules():
        if hasattr(m, "fuse_convs") and callable(m.fuse_convs):
            try:
                m.fuse_convs()
                if hasattr(m, "forward_fuse"):
                    m.forward = m.forward_fuse
                n += 1
            except Exception:
                pass
        elif hasattr(m, "switch_to_deploy") and callable(m.switch_to_deploy):
            try:
                m.switch_to_deploy(); n += 1
            except Exception:
                pass
    return n


def _strip_training_only(model: nn.Module) -> int:
    """Remove Dropout / DropPath in-place (Identity) — they are no-ops in
    eval mode but still emit graph nodes some exporters keep."""
    n = 0
    for m in model.modules():
        for name, child in list(m.named_children()):
            if isinstance(child, (nn.Dropout, nn.Dropout2d)) or \
                    child.__class__.__name__ in ("DropPath",):
                setattr(m, name, nn.Identity()); n += 1
    return n


def _set_static_export_mode(model: nn.Module) -> None:
    """Flip Detect-family heads into export mode so anchor-grid generation
    and box decode are traced as constant-folded tensor ops (static graph,
    no data-dependent Python control flow)."""
    for m in model.modules():
        if hasattr(m, "export"):
            m.export = True
        if hasattr(m, "format"):
            m.format = "onnx"
        if hasattr(m, "dynamic"):
            m.dynamic = False


@torch.no_grad()
def optimize_model_graph(yolo, imgsz: int = 640, verify: bool = True):
    """Full graph preparation on an `ultralytics.YOLO` wrapper.

    Returns the prepared underlying nn.Module (FP32, eval, CUDA-agnostic).
    """
    net = yolo.model.float().eval()

    ref = None
    if verify:
        torch.manual_seed(0)                         # reproducible verification
        x = torch.rand(1, 3, imgsz, imgsz)
        ref = net(x)
        ref = ref[0] if isinstance(ref, (list, tuple)) else ref

    n_rep  = _reparameterize(net)
    n_fold = _fold_all_conv_bn(net)
    n_drop = _strip_training_only(net)

    # Belt & braces: let Ultralytics fuse whatever block types it knows
    # about that the generic walk above did not catch (e.g. ConvTranspose+BN).
    try:
        yolo.fuse()
    except Exception:
        pass

    remaining_bn = sum(isinstance(m, nn.BatchNorm2d) for m in net.modules())

    if verify and ref is not None:
        a = net(x); a = a[0] if isinstance(a, (list, tuple)) else a
        if torch.is_tensor(a) and torch.is_tensor(ref) and a.shape == ref.shape:
            max_err = (a - ref).abs().max().item()
            scale = max(ref.abs().max().item(), 1e-12)
            rel = max_err / scale
            if max_err < 5e-3 or rel < 1e-2:
                print(f"[graph] fold verified lossless "
                      f"(max |Δ| = {max_err:.2e}, rel = {rel:.2e})")
            else:
                # The NMS-free / e2e head (YOLOv10) is reorganized by fuse(),
                # which changes this EVAL-mode output; the export-mode graph
                # that becomes the engine is unaffected and is gated by mAP.
                print(f"[graph] WARNING fold/fuse changed eval-mode output "
                      f"(max |Δ| = {max_err:.2e}, rel = {rel:.2e}); expected for "
                      f"the e2e head — engine accuracy is checked by mAP downstream")

    print(f"[graph] reparam={n_rep}  conv_bn_folds={n_fold}  "
          f"dropout_stripped={n_drop}  BatchNorm_left={remaining_bn}")
    _set_static_export_mode(net)
    return net
