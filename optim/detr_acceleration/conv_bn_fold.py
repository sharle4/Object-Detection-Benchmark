"""Conv2d + FrozenBatchNorm2d folding — the highest-ROI DETR lever.

Part 1 finding (cite in the report): for DETR / Conditional-DETR / DAB-DETR the
backbone is 65-71% of wall time, and inside it 28-32% is spent in
`FrozenBatchNorm2d` that is *never folded* into the preceding convolution —
measured ~13-14 ms/image, ~0 ms after folding. `torch.nn.utils.fusion.
fuse_conv_bn_eval` only knows `nn.BatchNorm2d`; the DETR family uses a custom
buffers-only `FrozenBatchNorm2d` (HF `DetrFrozenBatchNorm2d` and the DN-DETR
vendor `FrozenBatchNorm2d`), so we fold it ourselves.

A frozen BN with eps baked in computes, per channel:
    scale = weight / sqrt(running_var + eps)
    y     = x * scale + (bias - running_mean * scale)
Folding it into the preceding conv (weight W, optional bias c):
    W' = W * scale[:, None, None, None]
    b' = (c - running_mean) * scale + bias        (c = 0 when conv.bias is None)
which is exact in FP32. The mandatory equivalence check (forward before/after,
atol 1e-4) fails loudly if any pairing is wrong — a fold that silently changes
outputs is worse than no fold.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import torch
import torch.nn as nn

# FrozenBatchNorm forwards across the DETR family all hardcode eps=1e-5
# (HF DetrFrozenBatchNorm2d and the DN-DETR vendor backbone both do).
_FROZEN_BN_EPS = 1e-5


def _is_frozen_bn(module: nn.Module) -> bool:
    """Duck-type a DETR-family FrozenBatchNorm2d.

    Detected by name (HF prefixes the class: Detr/DeformableDetr/ConditionalDetr/
    DabDetrFrozenBatchNorm2d; the vendor calls it FrozenBatchNorm2d) plus the
    four buffers it carries. We avoid importing the HF classes so this works for
    every variant — and for the bare test double — without a transformers dep.
    """
    if "FrozenBatchNorm" not in type(module).__name__:
        return False
    return all(
        hasattr(module, b)
        for b in ("weight", "bias", "running_mean", "running_var")
    )


def count_frozen_bn(model: nn.Module) -> int:
    """Number of un-folded FrozenBatchNorm2d modules remaining in the tree."""
    return sum(1 for m in model.modules() if _is_frozen_bn(m))


@torch.no_grad()
def _fold_pair(conv: nn.Conv2d, bn: nn.Module) -> None:
    """Fold `bn`'s affine transform into `conv`'s weight/bias, in place."""
    scale = bn.weight / torch.sqrt(bn.running_var + _FROZEN_BN_EPS)  # [out_ch]

    fused_w = conv.weight * scale.reshape(-1, 1, 1, 1)
    conv_bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused_b = (conv_bias - bn.running_mean) * scale + bn.bias

    conv.weight = nn.Parameter(fused_w, requires_grad=conv.weight.requires_grad)
    conv.bias = nn.Parameter(fused_b, requires_grad=False)


def _fold_tree(module: nn.Module) -> int:
    """Recursively fold every (Conv2d, FrozenBatchNorm2d) adjacent pair.

    torchvision ResNet (the backbone for the whole DETR family) registers its
    submodules in forward order — conv1, bn1, conv2, bn2, conv3, bn3, ...,
    downsample(Sequential(conv, bn)). So "the FrozenBN immediately follows the
    conv" is exactly adjacency in `named_children()`, both for Sequential
    containers and for sibling attributes on a Bottleneck. We pair on that
    adjacency and replace the BN with nn.Identity.
    """
    folded = 0
    children = list(module.named_children())
    for (name_a, child_a), (name_b, child_b) in zip(children, children[1:]):
        if isinstance(child_a, nn.Conv2d) and _is_frozen_bn(child_b):
            if child_a.out_channels != child_b.weight.numel():
                continue  # not actually the conv feeding this BN; skip
            _fold_pair(child_a, child_b)
            setattr(module, name_b, nn.Identity())
            folded += 1
    # Recurse into all children (folded Identities have no children).
    for _, child in module.named_children():
        folded += _fold_tree(child)
    return folded


def _default_forward(model: nn.Module, x: torch.Tensor):
    """Run a forward pass that works for both bare conv stacks and HF models.

    HF DETR models take `pixel_values` as their first positional arg, so a
    positional call works for them and for nn.Sequential alike. Returns a list
    of tensors to compare (logits/pred_boxes for HF outputs, the tensor itself
    otherwise).
    """
    out = model(x)
    return _compare_tensors(out)


def _compare_tensors(out) -> List[torch.Tensor]:
    if torch.is_tensor(out):
        return [out]
    tensors: List[torch.Tensor] = []
    for attr in ("logits", "pred_boxes"):
        if hasattr(out, attr) and torch.is_tensor(getattr(out, attr)):
            tensors.append(getattr(out, attr))
    if tensors:
        return tensors
    if isinstance(out, (tuple, list)):
        return [t for t in out if torch.is_tensor(t)]
    raise TypeError(f"cannot extract comparison tensors from {type(out)}")


def fuse_conv_frozen_bn(
    model: nn.Module,
    *,
    sample_input: Optional[torch.Tensor] = None,
    forward_fn: Optional[Callable[[nn.Module, torch.Tensor], List[torch.Tensor]]] = None,
    verify: bool = True,
    atol: float = 1e-4,
    rtol: float = 0.0,
) -> nn.Module:
    """Fold every Conv2d+FrozenBatchNorm2d pair in `model`, in place.

    Args:
        model: any nn.Module; the DETR-family backbone is the target.
        sample_input: fixed tensor for the equivalence check. Required when
            `verify` is True. Use the Part 1 fixed image / a (1,3,640,640) tensor.
        forward_fn: optional `(model, x) -> list[Tensor]` used by the check;
            defaults to a positional forward that handles HF + Sequential.
        verify: run forward before/after and assert equivalence.
        atol, rtol: torch.allclose-style tolerance. The per-op fold is exact in
            real arithmetic, so on a tiny model (unit test) rtol=0 / atol=1e-4
            holds. On a full DETR the FINAL logits drift by a few 1e-4 purely
            from FP32 accumulation across 50+ layers (the transform is exact at
            the backbone; cf. Deformable passing at 2.7e-5), so callers pass a
            small rtol. The gate stays tight enough to catch a genuinely wrong
            fold (errors there are O(1e-2..1e1)); mAP equality is the definitive
            downstream check.

    Returns:
        The same model (mutated in place).

    Raises:
        RuntimeError: if folding changed any output beyond atol + rtol*max|ref|.
    """
    model.eval()
    fwd = forward_fn or _default_forward

    ref = None
    if verify:
        if sample_input is None:
            raise ValueError("verify=True requires sample_input for the equivalence check")
        with torch.inference_mode():
            ref = [t.clone() for t in fwd(model, sample_input)]

    n_folded = _fold_tree(model)

    max_err: Optional[float] = None
    if verify:
        with torch.inference_mode():
            new = fwd(model, sample_input)
        max_err = max(
            ((r - o).abs().max().item() for r, o in zip(ref, new)),
            default=0.0,
        )
        ref_absmax = max((r.abs().max().item() for r in ref), default=0.0)
        threshold = atol + rtol * ref_absmax
        if max_err > threshold:
            raise RuntimeError(
                f"conv+FrozenBN fold changed outputs by {max_err:.3e} > "
                f"atol+rtol*max|ref| = {threshold:.3e} (atol={atol:.1e}, rtol={rtol:.1e}, "
                f"max|ref|={ref_absmax:.3e}, {n_folded} pairs folded) — "
                f"folding is WRONG, refusing to proceed."
            )

    # Expose for the matrix runner's `notes` column / notebook tables.
    model._convbn_folded_pairs = n_folded         # type: ignore[attr-defined]
    model._convbn_equiv_max_err = max_err         # type: ignore[attr-defined]
    return model
