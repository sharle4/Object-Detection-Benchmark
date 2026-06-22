# Technique #10b — ONNX→trtexec fallback Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax.

**Goal:** A torch-install-independent TensorRT deployable-latency path: export DETR (detr/cond/dab) to static-640 ONNX, build+benchmark FP16/INT8 engines with the `trtexec` CLI, parse the latency, report speedup vs the Part-1 baseline.

**Architecture:** One module `onnx_trt.py` with pure, locally-tested helpers (`build_trtexec_cmd`, `parse_trtexec_latency`, `find_trtexec`) and Colab apply glue (`export_onnx`, `run_trtexec`), plus a `verify_onnx_trt.py` verifier. No matrix wiring (TRT stays a separate-runtime concern).

**Tech Stack:** Python 3.12 (Colab)/3.14 (local), torch (export, Colab), `trtexec` CLI (TensorRT), pytest (local). Local bar: `py_compile` + torch-free unit tests.

**Project convention:** one commit per technique — TDD step-by-step, single implementation commit at the end (spec + this plan are their own commits). Force-add docs (`docs/superpowers` is gitignored-but-tracked).

---

## File Structure

| File | Responsibility |
|------|----------------|
| `optim/detr_acceleration/onnx_trt.py` (create) | ONNX export + trtexec cmd/parse/run + binary discovery |
| `optim/detr_acceleration/tests/test_onnx_trt.py` (create) | Torch-free tests for the cmd builder + latency parser + probe |
| `optim/detr_acceleration/verify_onnx_trt.py` (create) | Colab verifier: export→trtexec→report vs Part-1 |
| `utils/notebooks/05_run_optim_experiments.ipynb` (modify) | A cell under Technique #10 for the ONNX→trtexec path |

---

## Task 1: Pure helpers (`build_trtexec_cmd`, `parse_trtexec_latency`, probes)

**Files:**
- Create: `optim/detr_acceleration/onnx_trt.py`
- Test: `optim/detr_acceleration/tests/test_onnx_trt.py`

- [ ] **Step 1: Write the failing tests**

```python
"""Torch-free unit tests for onnx_trt pure helpers (local bar)."""
from optim.detr_acceleration.onnx_trt import (
    build_trtexec_cmd,
    parse_trtexec_latency,
    trtexec_available,
)

SAMPLE = """\
[I] === Performance summary ===
[I] Throughput: 245.3 qps
[I] Latency: min = 4.0 ms, max = 4.6 ms, mean = 4.10 ms, median = 4.05 ms
[I] GPU Compute Time: min = 3.9 ms, max = 4.5 ms, mean = 4.02 ms, median = 3.98 ms, percentile(99%) = 4.40 ms
"""


def test_build_cmd_fp16():
    cmd = build_trtexec_cmd("m.onnx", precision="fp16")
    assert "--onnx=m.onnx" in cmd
    assert "--fp16" in cmd
    assert "--int8" not in cmd
    assert any(a.startswith("--iterations=") for a in cmd)


def test_build_cmd_int8_keeps_fp16_fallback():
    cmd = build_trtexec_cmd("m.onnx", precision="int8")
    assert "--int8" in cmd
    assert "--fp16" in cmd  # FP16 fallback for non-INT8 layers


def test_build_cmd_fp32_has_no_precision_flag():
    cmd = build_trtexec_cmd("m.onnx", precision="fp32")
    assert "--fp16" not in cmd
    assert "--int8" not in cmd


def test_build_cmd_engine_path_optional():
    assert not any(a.startswith("--saveEngine=") for a in build_trtexec_cmd("m.onnx"))
    cmd = build_trtexec_cmd("m.onnx", engine_path="e.plan")
    assert "--saveEngine=e.plan" in cmd


def test_parse_latency_extracts_gpu_compute():
    out = parse_trtexec_latency(SAMPLE)
    assert abs(out["mean_ms"] - 4.02) < 1e-6
    assert abs(out["median_ms"] - 3.98) < 1e-6
    assert abs(out["p99_ms"] - 4.40) < 1e-6
    assert abs(out["qps"] - 245.3) < 1e-6


def test_parse_latency_no_match_is_none():
    out = parse_trtexec_latency("no perf here")
    assert out["mean_ms"] is None and out["median_ms"] is None
    assert out["p99_ms"] is None and out["qps"] is None


def test_trtexec_available_returns_bool():
    assert isinstance(trtexec_available(), bool)
```

- [ ] **Step 2: Run to verify failure**

Run: `python -m pytest optim/detr_acceleration/tests/test_onnx_trt.py -q`
Expected: FAIL — `ModuleNotFoundError: optim.detr_acceleration.onnx_trt`.

- [ ] **Step 3: Create `onnx_trt.py` with the docstring + pure helpers**

```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `python -m pytest optim/detr_acceleration/tests/test_onnx_trt.py -q`
Expected: PASS (7 passed).

---

## Task 2: Colab glue — `export_onnx`, `run_trtexec`

**Files:**
- Modify: `optim/detr_acceleration/onnx_trt.py` (append)

- [ ] **Step 1: Append the glue**

```python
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
```

- [ ] **Step 2: Byte-compile**

Run: `python -m py_compile optim/detr_acceleration/onnx_trt.py`
Expected: exit 0.

- [ ] **Step 3: Re-run unit tests (glue must not break pure imports)**

Run: `python -m pytest optim/detr_acceleration/tests/test_onnx_trt.py -q`
Expected: PASS (7 passed).

---

## Task 3: `verify_onnx_trt.py`

**Files:**
- Create: `optim/detr_acceleration/verify_onnx_trt.py`

- [ ] **Step 1: Create the verifier**

```python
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
    import torch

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
```

- [ ] **Step 2: Byte-compile**

Run: `python -m py_compile optim/detr_acceleration/verify_onnx_trt.py`
Expected: exit 0.

---

## Task 4: Notebook 05 — ONNX→trtexec cell

**Files:**
- Modify: `utils/notebooks/05_run_optim_experiments.ipynb`

Edit via a Python script (not heredoc); clean-base dance at commit time.

- [ ] **Step 1: Insert a code cell after the Technique #10 verdict cell**

A Python edit script finds the code cell containing `verify_trt` and inserts a new code cell after it:

```python
# ONNX -> trtexec deployable LATENCY (torch_tensorrt is blocked on this torch).
# Export uses torch; trtexec is a CLI independent of the torch install, so it
# does NOT break torchvision. Run on a healthy runtime.
!python -m optim.detr_acceleration.verify_onnx_trt detr_r50 conditional_detr_r50 dab_detr_r50 --int8
```

Validate JSON (`python -m json.tool ... > NUL`). Delete the scratch script.

---

## Task 5: Final local verification + single commit

- [ ] **Step 1: Run the torch-free local suite**

Run: `python -m pytest optim/detr_acceleration/tests/test_onnx_trt.py optim/detr_acceleration/tests/test_op_configs.py optim/detr_acceleration/tests/test_run_matrix.py optim/detr_acceleration/tests/test_profile_ops.py optim/detr_acceleration/tests/test_tensorrt_compile.py -q`
Expected: PASS.

- [ ] **Step 2: Byte-compile the new modules**

Run: `python -m py_compile optim/detr_acceleration/onnx_trt.py optim/detr_acceleration/verify_onnx_trt.py`
Expected: exit 0.

- [ ] **Step 3: Commit (single; clean-base dance for the notebook)**

```bash
git add optim/detr_acceleration/onnx_trt.py \
        optim/detr_acceleration/verify_onnx_trt.py \
        optim/detr_acceleration/tests/test_onnx_trt.py
# + the cleaned utils/notebooks/05_run_optim_experiments.ipynb
git commit -m "feat(optim): technique #10b ONNX->trtexec deployable-latency path"
```

---

## Self-Review (spec coverage)

- export_onnx → Task 2. ✓  trtexec cmd/parse/find → Task 1. ✓  run_trtexec → Task 2. ✓
- verify_onnx_trt (FP16/INT8 latency + Part-1 speedup, honest on missing trtexec) → Task 3. ✓
- notebook cell → Task 4. ✓  no matrix wiring → respected. ✓
- latency-only / mAP noted → reflected in docstrings + verifier (no mAP path). ✓
- pure helpers locally tested → Task 1. ✓
