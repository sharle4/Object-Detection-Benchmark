# Technique #10b — ONNX→trtexec fallback (deployable latency) — design

**Date:** 2026-06-15
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved (brainstorm Q&A — user picked ONNX→trtexec / latency-core-now), pre-plan

## Problem

The torch_tensorrt path for technique #10 is **blocked on Colab's torch ~2.10**: installing
`torch-tensorrt`/`nvidia-modelopt` swaps torch/torchvision to an ABI-incompatible pair, so
`operator torchvision::nms does not exist` and every HF DETR model load fails (confirmed on
the 2026-06-15 T4 run). We still want a TensorRT **deployable number**, so we pivot to the
fallback the spec named: **ONNX→trtexec**. The trtexec CLI builds and benchmarks the engine
and is **independent of the torch install**, so it can't break torchvision.

## Decisions (from the brainstorm)

1. **Path: ONNX export (torch) → trtexec (CLI).** Export on a healthy runtime with
   `torch.onnx.export`; build + bench the engine with `trtexec`.
2. **Scope: latency core now; mAP noted.** Deliver ONNX export + trtexec FP16/INT8 **latency**
   (parsed, unit-tested) + a verifier reporting speedup vs the Part-1 baseline. **mAP@640 is
   documented, not computed**: FP16 is ~lossless (use the team's native mAP as the reference);
   calibrated INT8 mAP needs a polygraphy/TRT-Python calibrator → future work. trtexec returns
   no outputs, so mAP would need a separate inference path — deliberately out of scope.
3. **Models: detr / conditional / dab.** Deformable's `MultiScaleDeformableAttention` is a
   custom op that won't export to standard ONNX (no plugin) → skip, record the failure.

## Architecture

New module `optim/detr_acceleration/onnx_trt.py`:

- `export_onnx(model, sample_input, out_path, *, opset=17) -> str` — `torch.onnx.export` via a
  thin `_ExportWrapper(nn.Module)` whose `forward(pixel_values)` calls the HF model and returns
  plain `(logits, pred_boxes)` tensors (ONNX export wants tensors, not a `ModelOutput`). Static
  640×640, batch 1.
- `find_trtexec() -> Optional[str]` — locate the binary: `shutil.which("trtexec")`, then known
  paths (`/usr/src/tensorrt/bin/trtexec`, `/usr/local/tensorrt/bin/trtexec`,
  `/usr/local/cuda/bin/trtexec`).
- `trtexec_available() -> bool` — `find_trtexec() is not None`.
- `build_trtexec_cmd(onnx_path, *, precision="fp16", iterations=1000, warmup_ms=200,
  engine_path=None, trtexec="trtexec") -> List[str]` — **pure, torch-free, unit-tested**.
  `fp16 -> --fp16`; `int8 -> --int8 --fp16` (FP16 fallback for layers TRT won't INT8 — the
  loose "mixed" intent without a calibrator); `fp32 -> neither`.
- `parse_trtexec_latency(stdout: str) -> dict` — **pure, torch-free, unit-tested**. Extracts
  trtexec's `GPU Compute Time: ... mean = X ms, median = X ms, percentile(99%) = X ms` and the
  `Throughput: X qps`. Returns `{mean_ms, median_ms, p99_ms, qps}` (missing keys -> None).
- `run_trtexec(onnx_path, *, precision, **kw) -> dict` — subprocess (`find_trtexec` first),
  capture stdout, `parse_trtexec_latency`. Colab.

New verifier `optim/detr_acceleration/verify_onnx_trt.py`:

- `python -m optim.detr_acceleration.verify_onnx_trt [models...] [--int8]`.
- Per model: load (torch) → `export_onnx` → `run_trtexec` FP16 (and INT8 with `--int8`) →
  print latency + speedup vs the Part-1 baseline mean (`results/distill/baseline_detr_family.csv`).
  Honest when trtexec is missing (prints where to get it) or export/build fails (records it).

No changes to `op_configs`/`run_matrix`/`profile_ops` — TRT stays out of the matrix (see the
torch_tensorrt decision; this path is also a separate runtime concern).

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `build_trtexec_cmd` | assemble the trtexec argv | none (pure) | local |
| `parse_trtexec_latency` | parse latency from stdout | re (pure) | local |
| `find_trtexec` / `trtexec_available` | locate the binary | shutil/os | local (returns None/bool) |
| `export_onnx` | HF model → static-640 ONNX | torch (lazy) | Colab |
| `run_trtexec` | subprocess + parse | subprocess (lazy) | Colab |
| `verify_onnx_trt.main` | export→build→report vs Part-1 | torch, utils (lazy) | Colab |

## Testing strategy

- **Local (no torch):** `tests/test_onnx_trt.py` —
  - `build_trtexec_cmd` fp16/int8/fp32 flag sets + `--onnx=`/`--iterations=` present.
  - `parse_trtexec_latency` over a representative trtexec stdout snippet → expected
    mean/median/p99/qps; a no-match string → all None, no raise.
  - `trtexec_available()` returns a bool without raising.
  - `py_compile` on `onnx_trt.py` + `verify_onnx_trt.py`.
- **Colab (T4, user action), healthy runtime:**
  `python -m optim.detr_acceleration.verify_onnx_trt detr_r50 conditional_detr_r50 dab_detr_r50 --int8`
  → per-model FP16/INT8 trtexec latency + speedup vs Part-1.

## Out of scope

- mAP computation (FP16 ~lossless reference is the team's native mAP; INT8 calibrated mAP =
  future via polygraphy/TRT-Python). trtexec returns no outputs.
- Deformable (MSDA won't export without a plugin).
- Putting TRT back in the matrix (it's a separate-runtime concern).
- torch_tensorrt (blocked on Colab torch ~2.10).

## Risks

- **trtexec not installed on Colab** — `find_trtexec` searches the known locations; the
  verifier prints how to obtain it (TensorRT ships it; often under `/usr/src/tensorrt/bin`). If
  truly absent, the TRT-Python-API build is the next fallback (not built).
- **ONNX export fails for some HF op** — caught per model, recorded, others continue. opset 17;
  bump if a node is unsupported.
- **INT8 without a calibration cache is latency-valid but accuracy-poor** — we report INT8
  *latency* only and flag that calibrated INT8 accuracy is future work.
