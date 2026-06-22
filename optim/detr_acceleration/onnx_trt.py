"""ONNX -> trtexec TensorRT path (technique #10b) — deployable latency.

torch_tensorrt is blocked on Colab's torch ~2.10 (installing it swaps
torch/torchvision -> `operator torchvision::nms does not exist` -> all HF DETR
loads fail). This path is torch-install-independent: export the model to ONNX
with torch on a healthy runtime, then build+benchmark the engine with the
`trtexec` CLI (ships with TensorRT). Scope: detr/cond/dab (Deformable's MSDA
won't export). Latency only — trtexec returns no outputs, so mAP@640 is noted,
not computed (FP16 ~lossless vs the team's native mAP; calibrated INT8 mAP via
polygraphy/TRT-Python is future work).

Pure helpers (build_trtexec_cmd / parse_trtexec_latency / find_trtexec) are
torch-free and locally unit-tested; export_onnx / run_trtexec are Colab glue.
"""
from __future__ import annotations

import os
import re
import shutil
from typing import Dict, List, Optional

_KNOWN_TRTEXEC = (
    "/usr/src/tensorrt/bin/trtexec",
    "/usr/local/tensorrt/bin/trtexec",
    "/usr/local/cuda/bin/trtexec",
    "/opt/tensorrt/bin/trtexec",
)


# --------------------------------------------------------------------------- #
# Pure helpers (no torch) - unit-tested locally.
# --------------------------------------------------------------------------- #
def find_trtexec() -> Optional[str]:
    """Path to the trtexec binary, or None. PATH first, then known locations."""
    found = shutil.which("trtexec")
    if found:
        return found
    for p in _KNOWN_TRTEXEC:
        if os.path.exists(p):
            return p
    return None


def trtexec_available() -> bool:
    return find_trtexec() is not None


def build_trtexec_cmd(
    onnx_path: str,
    *,
    precision: str = "fp16",
    iterations: int = 1000,
    warmup_ms: int = 200,
    engine_path: Optional[str] = None,
    trtexec: str = "trtexec",
) -> List[str]:
    """Assemble the trtexec argv. Pure (no I/O).

    fp16 -> --fp16; int8 -> --int8 --fp16 (FP16 fallback for layers TRT won't
    quantize — the loose "mixed" intent without a calibrator); fp32 -> neither.
    """
    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--iterations={iterations}",
        f"--warmUp={warmup_ms}",
        f"--avgRuns={iterations}",
    ]
    if precision == "fp16":
        cmd.append("--fp16")
    elif precision == "int8":
        cmd += ["--int8", "--fp16"]
    elif precision != "fp32":
        raise ValueError(f"unknown precision: {precision}")
    if engine_path:
        cmd.append(f"--saveEngine={engine_path}")
    return cmd


_RE_GPU = re.compile(
    r"GPU Compute Time:.*?mean = ([\d.]+) ms.*?median = ([\d.]+) ms"
    r"(?:.*?percentile\([\d.]+%\) = ([\d.]+) ms)?",
)
_RE_QPS = re.compile(r"Throughput: ([\d.]+) qps")


def parse_trtexec_latency(stdout: str) -> Dict[str, Optional[float]]:
    """Pull GPU Compute Time mean/median/p99 + throughput from trtexec stdout.

    Returns {mean_ms, median_ms, p99_ms, qps}; any field that doesn't match is
    None (caller decides). Pure.
    """
    out: Dict[str, Optional[float]] = {
        "mean_ms": None, "median_ms": None, "p99_ms": None, "qps": None,
    }
    m = _RE_GPU.search(stdout)
    if m:
        out["mean_ms"] = float(m.group(1))
        out["median_ms"] = float(m.group(2))
        out["p99_ms"] = float(m.group(3)) if m.group(3) else None
    q = _RE_QPS.search(stdout)
    if q:
        out["qps"] = float(q.group(1))
    return out


# --------------------------------------------------------------------------- #
# Colab glue (lazy torch / subprocess).
# --------------------------------------------------------------------------- #
def export_onnx(model, sample_input, out_path: str, *, opset: int = 17) -> str:
    """Export an HF DETR model to a static ONNX graph at sample_input's shape.

    Wraps the model so ONNX export sees a clean (pixel_values) -> (logits,
    pred_boxes) tensor signature instead of an HF ModelOutput.
    """
    import torch

    class _ExportWrapper(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values)
            return o.logits, o.pred_boxes

    wrapper = _ExportWrapper(model).eval()
    torch.onnx.export(
        wrapper,
        (sample_input,),
        out_path,
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        opset_version=opset,
        do_constant_folding=True,
    )
    return out_path


def run_trtexec(onnx_path: str, *, precision: str = "fp16", iterations: int = 1000,
                warmup_ms: int = 200, engine_path: Optional[str] = None) -> Dict:
    """Build+bench the engine with trtexec; return parsed latency + raw stdout.

    Raises FileNotFoundError if trtexec isn't found (verifier prints guidance).
    """
    import subprocess

    exe = find_trtexec()
    if exe is None:
        raise FileNotFoundError(
            "trtexec not found. It ships with TensorRT (often "
            "/usr/src/tensorrt/bin/trtexec). Install TensorRT or add it to PATH."
        )
    cmd = build_trtexec_cmd(
        onnx_path, precision=precision, iterations=iterations,
        warmup_ms=warmup_ms, engine_path=engine_path, trtexec=exe,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    out = proc.stdout + "\n" + proc.stderr
    parsed = parse_trtexec_latency(out)
    parsed["returncode"] = proc.returncode
    parsed["stdout"] = out
    return parsed
