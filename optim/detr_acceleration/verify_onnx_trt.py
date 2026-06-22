"""Colab verifier for the ONNX->trtexec path (technique #10b, deployable latency).

Per model: load (torch) -> export static-640 ONNX -> trtexec FP16 (and INT8 with
--int8) -> print latency + speedup vs the Part-1 baseline mean. torch_tensorrt is
NOT used (blocked on Colab torch ~2.10); trtexec is torch-install-independent.

Usage on Colab (healthy runtime, after utils/*.py Export cells):
    python -m optim.detr_acceleration.verify_onnx_trt detr_r50
    python -m optim.detr_acceleration.verify_onnx_trt detr_r50 conditional_detr_r50 dab_detr_r50 --int8
"""
from __future__ import annotations

import csv
import importlib
import sys
from pathlib import Path

PART1_CSV = (
    Path(__file__).resolve().parents[2] / "results" / "distill" / "baseline_detr_family.csv"
)


def _part1_baseline():
    out = {}
    if PART1_CSV.exists():
        with PART1_CSV.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    out[row["model"]] = float(row["latency_mean_ms"])
                except (KeyError, ValueError):
                    pass
    return out


def verify(model_name: str, run_int8: bool) -> None:
    from optim.detr_acceleration.onnx_trt import (
        export_onnx,
        run_trtexec,
        trtexec_available,
    )
    from optim.detr_acceleration.op_configs import get_input

    print(f"\n========== {model_name}  (ONNX->trtexec, #10b) ==========")
    print(f"[deps] trtexec={trtexec_available()}")
    if not trtexec_available():
        print("  trtexec not found - it ships with TensorRT "
              "(often /usr/src/tensorrt/bin/trtexec). Install TensorRT / add to PATH.")
        return

    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    load = importlib.import_module(f"models.detr.{model_name}.load").load_model
    onnx_path = f"/tmp/{model_name}_640.onnx"
    try:
        export_onnx(load(), x, onnx_path)
        print(f"[onnx] exported -> {onnx_path}")
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[onnx] export FAILED -> {type(e).__name__}: {e}")
        return

    base = _part1_baseline().get(model_name)
    for precision in (["fp16"] + (["int8"] if run_int8 else [])):
        try:
            r = run_trtexec(onnx_path, precision=precision)
            if r["median_ms"] is None:
                print(f"[trt {precision:4s}] build/parse FAILED (rc={r['returncode']}); "
                      "see stdout tail below")
                print("\n".join(r["stdout"].splitlines()[-15:]))
                continue
            sp = f"{base / r['median_ms']:.3f}x vs Part1" if base else "n/a"
            print(f"[trt {precision:4s}] median={r['median_ms']:.2f}ms "
                  f"mean={r['mean_ms']:.2f}ms qps={r['qps']}  ({sp})")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[trt {precision:4s}] FAILED -> {type(e).__name__}: {e}")


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - TensorRT needs a GPU.")
    run_int8 = "--int8" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_int8=run_int8)
        except Exception:  # noqa: BLE001
            import traceback
            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
