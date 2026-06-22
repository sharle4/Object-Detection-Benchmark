"""FP16 mixed precision - DETR accel technique #2.

Part 1 finding (the lever's justification): everything runs FP32, leaving the
T4 Tensor Cores idle (65 TFLOPS FP16 vs 8 TFLOPS FP32). Two ways to use them:

  - autocast (run_with_autocast / AutocastWrapper): weights stay FP32, the
    autocast policy casts conv/linear/matmul activations to FP16 on the fly and
    keeps reductions / norms / softmax in FP32 for numerical stability. No
    weight surgery, reversible, safest for accuracy.
  - static half() (convert_to_half): casts the whole model + input to FP16.
    Lower memory and launch overhead, but every op runs FP16 (including the
    numerically sensitive ones) - validate mAP carefully.

Both are lossy. There is no exact-equivalence assert (unlike conv+BN fold);
correctness is checked downstream via mAP (accept <= 0.3 drop, flag larger).

`capture_activation_dtypes` answers the spec's "report which ops stay FP32":
it hooks every leaf module and records its output dtype during a forward pass,
so the FP16/FP32 split of the autocast policy is visible per module.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict

import torch
import torch.nn as nn


def dtype_histogram(model: nn.Module) -> Dict[str, int]:
    """Count model parameters by dtype, e.g. {'torch.float32': 248}."""
    c: Counter[str] = Counter()
    for p in model.parameters():
        c[str(p.dtype)] += 1
    return dict(c)


def convert_to_half(model: nn.Module) -> nn.Module:
    """Static FP16 cast (in place). Caller must also cast the input: x.half().

    Returns the model so it composes: convert_to_half(load_model()).
    """
    model.half()
    return model


class AutocastWrapper(nn.Module):
    """Wrap a model so its forward runs under torch.autocast.

    Lets `utils.loop_bench.benchmark_inference(wrapped, x)` measure autocast
    latency with no change to the bench harness. device_type is inferred from
    the input each forward (cuda -> fp16 autocast per spec; cpu falls through
    unchanged, since cuda autocast no-ops on CPU tensors and cpu+fp16 autocast
    is unsupported - keeps unit tests runnable off-GPU).
    """

    def __init__(self, model: nn.Module, dtype: torch.dtype = torch.float16):
        super().__init__()
        self.model = model
        self.dtype = dtype

    def forward(self, x):  # noqa: D401
        if not x.is_cuda:
            return self.model(x)
        with torch.autocast(device_type="cuda", dtype=self.dtype):
            return self.model(x)


def run_with_autocast(model: nn.Module, input_tensor: torch.Tensor,
                      dtype: torch.dtype = torch.float16):
    """One-shot inference under autocast (weights FP32, activations cast).

    Returns the model output. For benchmarking, wrap with AutocastWrapper
    instead so the bench harness can call it repeatedly.
    """
    model.eval()
    device_type = "cuda" if input_tensor.is_cuda else "cpu"
    with torch.inference_mode():
        if device_type == "cpu" and dtype == torch.float16:
            return model(input_tensor)  # cpu fp16 autocast unsupported
        with torch.autocast(device_type=device_type, dtype=dtype):
            return model(input_tensor)


def capture_activation_dtypes(
    model: nn.Module,
    input_tensor: torch.Tensor,
    *,
    autocast: bool = True,
    dtype: torch.dtype = torch.float16,
) -> Dict[str, str]:
    """Forward `model` and record each leaf module's output dtype.

    Reveals the autocast policy's FP16/FP32 split: conv/linear/matmul outputs
    come back FP16, while norms / softmax / reductions stay FP32. Keys are
    `"{qualified_name}::{ClassName}"`; values are dtype strings.
    """
    model.eval()
    records: Dict[str, str] = {}

    def _first_tensor(obj):
        if torch.is_tensor(obj):
            return obj
        if isinstance(obj, (tuple, list)):
            for o in obj:
                t = _first_tensor(o)
                if t is not None:
                    return t
        return None

    handles = []
    for name, module in model.named_modules():
        if len(list(module.children())) > 0:
            continue  # leaf modules only
        cls = type(module).__name__

        def _hook(_mod, _inp, out, _name=name, _cls=cls):
            t = _first_tensor(out)
            if t is not None:
                records[f"{_name}::{_cls}"] = str(t.dtype)

        handles.append(module.register_forward_hook(_hook))

    try:
        use_autocast = autocast and input_tensor.is_cuda
        with torch.inference_mode():
            if use_autocast:
                with torch.autocast(device_type="cuda", dtype=dtype):
                    model(input_tensor)
            else:
                model(input_tensor)
    finally:
        for h in handles:
            h.remove()

    return records


def summarize_dtype_split(activation_dtypes: Dict[str, str]) -> Dict[str, int]:
    """Collapse capture_activation_dtypes() to a {dtype: n_modules} count."""
    c: Counter[str] = Counter(activation_dtypes.values())
    return dict(c)
