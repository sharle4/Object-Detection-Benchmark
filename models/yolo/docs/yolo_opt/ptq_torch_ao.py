"""
ptq_torch_ao.py — PTQ INT8 via PyTorch's torch.ao FX-graph quantization.

Pipeline (matches the standard recipe from Krishnamoorthi 2018, sec 3.2):
  1. fx.symbolic_trace the model to get a Graph.
  2. Insert observers (HistogramObserver for activations -> entropy / KL calib;
     PerChannelMinMaxObserver for weights -> per-output-channel symmetric).
  3. Run N calibration batches in eval mode to populate observer histograms.
  4. Convert: fuse Conv-BN-ReLU/SiLU, quantize weights, freeze scales/zero-pts.
  5. Save the quantized state_dict + a TorchScript module for deployment.

Notes specific to YOLO:
 * SiLU support in fbgemm/qnnpack is via observation, not a fused kernel —
   the Conv-BN fusion still works, but the SiLU stays as a (dequant -> silu ->
   quant) sandwich. This is *exactly* the case TensorRT handles better; we
   surface it here so the comparison vs ptq_tensorrt.py is meaningful.
 * The Detect head contains DFL (distribution focal loss) softmax+matmul —
   we leave it in FP32 by *not* tracing past it (see SKIP_MODULES below).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch.ao.quantization import (
    QConfig, HistogramObserver, PerChannelMinMaxObserver,
    QConfigMapping, get_default_qconfig_mapping,
)
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx
from torch.utils.data import DataLoader

from models import load, dummy_input, MODEL_ZOO

# Modules we'd rather not quantize (numerically sensitive head ops).
SKIP_MODULES = ("Detect", "v10Detect", "DFL", "Segment", "Pose")


def make_qconfig() -> QConfig:
    """Symmetric per-channel weights, asymmetric per-tensor activations (histogram).
    This is the configuration that consistently wins in Wu et al. 2020
    (Integer Quantization for Deep Learning Inference: Principles and
    Empirical Evaluation, table 4)."""
    act = HistogramObserver.with_args(
        quant_min=0, quant_max=255, dtype=torch.quint8, reduce_range=False,
    )
    wt = PerChannelMinMaxObserver.with_args(
        quant_min=-128, quant_max=127, dtype=torch.qint8,
        qscheme=torch.per_channel_symmetric,
    )
    return QConfig(activation=act, weight=wt)


def calibration_loader(n_batches: int, batch: int, size: int) -> DataLoader:
    """Random calibration is bad — Krishnamoorthi 2018 sec 4.1.
    Replace this with COCO val images for real numbers. Random is here so
    the script runs end-to-end without a dataset."""
    class _RandSet(torch.utils.data.Dataset):
        def __len__(self): return n_batches * batch
        def __getitem__(self, _): return torch.randn(3, size, size)
    return DataLoader(_RandSet(), batch_size=batch, num_workers=0)


def quantize(cfg: str, calib_batches: int, batch: int, size: int, out: Path):
    print(f"\n=== PTQ-INT8 (torch.ao) {cfg} ===")
    _, model = load(cfg, device="cpu")     # torch.ao quantization runs on CPU
    model.eval()

    # Build qconfig mapping — global qconfig, but skip sensitive modules.
    qcfg = make_qconfig()
    qmap = QConfigMapping().set_global(qcfg)
    for name, m in model.named_modules():
        if type(m).__name__ in SKIP_MODULES:
            qmap.set_module_name(name, None)

    example = dummy_input(batch=1, size=size, device="cpu")
    try:
        prepared = prepare_fx(model, qmap, example_inputs=(example,))
    except Exception as e:
        # Some YOLO variants have control flow that breaks symbolic_trace.
        # The Ultralytics Detect head is the usual culprit — skip it via
        # `non_traceable_module_class` or use `torch.fx.wrap`.
        print(f"  [prepare_fx failed: {e!r}] — falling back to eager-mode quant on Conv layers only")
        return _eager_fallback(model, cfg, calib_batches, batch, size, out)

    # Calibration
    print(f"  calibrating with {calib_batches} batches of {batch}…")
    loader = calibration_loader(calib_batches, batch, size)
    with torch.inference_mode():
        for i, xb in enumerate(loader):
            prepared(xb)
            if i >= calib_batches: break

    # Convert
    quantised = convert_fx(prepared)
    out.mkdir(parents=True, exist_ok=True)
    sd_path = out / f"{cfg}_int8_torchao.pt"
    torch.save(quantised.state_dict(), sd_path)
    print(f"  -> {sd_path}")

    # TorchScript export for deployment
    try:
        ts = torch.jit.trace(quantised, example, strict=False)
        ts_path = out / f"{cfg}_int8_torchao.ts.pt"
        ts.save(str(ts_path))
        print(f"  -> {ts_path}")
    except Exception as e:
        print(f"  [torchscript export skipped: {e!r}]")


def _eager_fallback(model, cfg, calib_batches, batch, size, out: Path):
    """Last-resort: quantize only the obviously-safe Conv-BN-ReLU/SiLU sequences."""
    from torch.ao.quantization import quantize_dynamic
    qmodel = quantize_dynamic(model, {torch.nn.Conv2d, torch.nn.Linear}, dtype=torch.qint8)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{cfg}_int8_dyn.pt"
    torch.save(qmodel.state_dict(), p)
    print(f"  -> {p} (dynamic quant fallback)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs",  nargs="+", default=list(MODEL_ZOO))
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size",  type=int, default=640)
    ap.add_argument("--calib", type=int, default=32, help="number of calib batches")
    ap.add_argument("--out",   default="results/int8_torchao")
    args = ap.parse_args()
    for cfg in args.cfgs:
        quantize(cfg, args.calib, args.batch, args.size, Path(args.out))
