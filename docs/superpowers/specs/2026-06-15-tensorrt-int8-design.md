# Technique #10 — TensorRT (`+trt`, `+trt-int8`) — design

**Date:** 2026-06-15
**Owner:** Antoine (P5 — DETR family + shared utils)
**Status:** approved (brainstorm Q&A — user picked torch_tensorrt-first / INT8-mixed / fixed-640 mAP), pre-plan

## Problem

Part 1 found the DETR family is bottlenecked at bs=1 on the T4 by (a) the ResNet-50
backbone (Conv2d, 65–71 % of time on the small models) and (b) kernel-launch overhead in
the transformer head. The optimization roadmap's deployment lever is **TensorRT**: graph
capture + per-shape-tuned FP16/INT8 tensor-core kernels. INT8 tensor cores on a T4 run
~2× FP16, but LayerNorm/softmax must stay FP16 — so the T4 sweet spot is a **mixed
INT8-backbone + FP16-head** engine. This is technique #10, the "deployable number" angle
(separate from the eager/compile matrix rows).

This is also the scope where TRT *shines* for this family: **detr / conditional / dab**.
Deformable's `MultiScaleDeformableAttention` is a custom CUDA op TRT cannot lower without a
plugin, so it stays a graph break / engine-build failure — recorded, never fatal.

## Decisions (from the brainstorm)

1. **Backend: torch_tensorrt (dynamo) first, ONNX→trtexec fallback.** The dynamo backend
   reuses the existing `torch.compile` scaffold, tolerates HF DETR graph breaks (falls back
   to eager for unsupported subgraphs), and slots in as ordinary matrix configs. If no
   torch_tensorrt wheel exists for Colab's bleeding-edge torch (currently ~2.10.0+cu128),
   we pivot to ONNX export + `trtexec` — documented in the module, **built only if needed**.
2. **Precision: INT8-mixed, with an FP16 engine as the foundation + fallback.** INT8-mixed
   *is* "INT8 backbone + FP16 head", so the FP16 engine is built anyway. Shipping both
   configs means a flaky INT8 calibration on Colab still yields a real deployable number and
   a clean mAP reference.
3. **mAP: fixed-640 "deployable mAP@640".** Build a static 640×640 engine and evaluate mAP
   on the COCO subset resized to 640×640. Reported as a **separate** deployment metric — NOT
   directly comparable to the team's native ~800px mAP (noted everywhere it appears).
4. **torch.compile: no code change.** The `+compile`/`+superfast` failures in the last run
   were already fixed in commit `31d0e38` (`torch._dynamo.reset()` per config +
   superfast head-compile `mode="default"`). Action = re-run on T4; debug specific
   survivors if any. Out of scope for this spec.

## Two new matrix configs

| Config       | What                                                        | Precision           |
|--------------|-------------------------------------------------------------|---------------------|
| `+trt`       | torch_tensorrt dynamo, static 640×640 engine                | FP16 `{half,float}` |
| `+trt-int8`  | INT8 backbone + FP16 head, COCO-calibrated (modelopt PTQ)   | mixed INT8/FP16     |

Both are headline **`run_matrix`** rows (wall-clock `cuda.Event`, the deployable number).
**Neither goes in `profile_ops`** — a TRT engine is a single fused artifact that collapses
to `fused/other` (the same opacity as compiled configs), so per-op deltas carry no signal.

## Architecture

New lever module `optim/detr_acceleration/tensorrt_compile.py`:

- `tensorrt_available() -> bool` — `import torch_tensorrt` works?
- `ensure_torch_tensorrt(*, quiet=True) -> bool` — best-effort pip-install matched to the
  installed torch; return availability. (Colab setup also installs it; this is the in-code
  guard so a missing wheel degrades to a recorded `notes` failure, not a crash.)
- `modelopt_available() -> bool` — `import modelopt.torch.quantization` works? (INT8 only.)
- `int8_layer_filter(name: str, *, backbone_prefix="model.backbone") -> bool` — **pure,
  torch-free** predicate: `True` if a layer (by qualified name) should be quantized to INT8
  (backbone) vs left FP16 (encoder/decoder/heads/everything else). The single source of
  truth for "mixed" = backbone-only INT8. Locally unit-tested.
- `build_modelopt_quant_config(model_named_modules, *, backbone_prefix=...) -> dict` — pure
  helper assembling modelopt's wildcard enable/disable quant config from `int8_layer_filter`
  over the model's module names. Torch-free (takes an iterable of names). Locally tested.
- `compile_tensorrt(model, *, sample_input, precision="fp16", calib_loader=None,
  backbone_prefix="model.backbone")` — the Colab apply path:
  - FP16: `torch_tensorrt.compile(model, ir="dynamo", inputs=[sample_input],
    enabled_precisions={float16, float32})`.
  - INT8: `modelopt.torch.quantization.quantize(model, cfg, forward_loop)` where `cfg` comes
    from `build_modelopt_quant_config` (backbone INT8, rest disabled→FP16) and `forward_loop`
    runs ~100–200 calibration images through the model; then
    `torch_tensorrt.compile(..., enabled_precisions={int8, float16, float32})`.
  - Returns the compiled module, callable exactly like `model` (so `benchmark_inference` and
    `detr_adapter` consume it unchanged).
- `make_calibration_loader(n=128, size=640)` — yields up to `n` 640×640 calibration tensors
  from the team's `CocoSubsetDataset` (seed=42 subset). Lazy torch/utils import.

New verifier `optim/detr_acceleration/verify_trt.py` (mirrors `verify_compile.py`, shares
`verify_common`):

- `python -m optim.detr_acceleration.verify_trt [model] [--int8] [--map]`.
- Prints the install/availability verdict (torch_tensorrt + modelopt), benches FP16 (and
  INT8 if `--int8`) against the in-session FP32 baseline on `op_configs.get_input()` (640²),
  and with `--map` reports deployable mAP@640. Honest when a backend is unavailable
  (prints the pip line and the ONNX-fallback pointer) or when the engine build fails.

Wiring (the established one-technique pattern):

- `op_configs.build_config_model`: one new branch handling `+trt` / `+trt-int8` (lazy import
  of `tensorrt_compile`; `+trt-int8` builds the calib loader). `KNOWN_CONFIGS` gains both.
- `run_matrix.BASE_CONFIGS`: append `+trt`, `+trt-int8`; `backend="tensorrt"` for both in
  `make_row`.
- `profile_ops.PROFILED_CONFIGS`: **unchanged** (see above). The drift-guard test stays green
  because it only asserts `BASE_CONFIGS/PROFILED_CONFIGS ⊆ KNOWN_CONFIGS`.
- `utils/notebooks/05_run_optim_experiments.ipynb`: a setup pip line
  (`torch-tensorrt`, `nvidia-modelopt`) and a `### Technique #10 — TensorRT` section calling
  `verify_trt` and noting the deployable-number / mAP@640 framing.

## Components & boundaries

| Unit | Responsibility | Depends on | Tested |
|------|----------------|------------|--------|
| `tensorrt_available` / `modelopt_available` | import probes | stdlib | local (bool) |
| `ensure_torch_tensorrt` | pip-install matched to torch | pip subprocess | Colab |
| `int8_layer_filter` | backbone→INT8 vs head→FP16 predicate | none (pure) | local |
| `build_modelopt_quant_config` | assemble modelopt wildcard config | `int8_layer_filter` | local |
| `make_calibration_loader` | 640² COCO calib tensors | torch, utils (lazy) | Colab |
| `compile_tensorrt` | build FP16/INT8 engine | torch_tensorrt, modelopt (lazy) | Colab |
| `verify_trt.main` | install verdict, bench, mAP@640 | torch, op_configs, verify_common (lazy) | Colab |
| `build_config_model` `+trt*` branch | matrix integration | `tensorrt_compile` (lazy) | Colab |

## Testing strategy

- **Local (no torch):** `tests/test_tensorrt_compile.py` —
  - `int8_layer_filter` returns `True` for `model.backbone.*` names, `False` for
    `model.encoder.*` / `model.decoder.*` / `class_labels_classifier` / `bbox_predictor`.
  - `build_modelopt_quant_config` over a representative name list disables exactly the
    non-backbone layers and enables backbone Conv/Linear.
  - `tensorrt_available()` / `modelopt_available()` return `bool` without raising.
  - drift guard: `+trt`,`+trt-int8` ∈ `KNOWN_CONFIGS`; `BASE_CONFIGS ⊆ KNOWN_CONFIGS`.
  - `py_compile` on `tensorrt_compile.py` + `verify_trt.py`.
- **Colab (T4, user action):**
  - `python -m optim.detr_acceleration.verify_trt detr_r50 --int8 --map` → FP16 + INT8
    latency vs FP32 baseline + deployable mAP@640.
  - `python -m optim.detr_acceleration.run_matrix` → `+trt`/`+trt-int8` rows for
    detr/cond/dab; Deformable rows record the MSDA build failure in `notes`.

## Out of scope

- ONNX→trtexec path — documented as the fallback in the module docstring; implemented only
  if torch_tensorrt has no Colab wheel (separate follow-up).
- Deformable INT8/TRT via an MSDA plugin (large, custom-plugin effort).
- INT8 on the head (LayerNorm/softmax) — deliberately kept FP16.
- Native-800px / dynamic-shape TRT mAP — we report deployable mAP@640 only.
- torch.compile fixes — already landed (`31d0e38`); re-run, not re-code.

## Risks

- **torch_tensorrt wheel for torch 2.10 may not exist** (primary). Mitigated: `+trt*` configs
  degrade to a recorded `notes` failure (matrix continues), the verifier prints the pip line,
  and the ONNX→trtexec fallback is the documented pivot.
- **modelopt / torch_tensorrt API drift on bleeding-edge Colab** — the exact INT8 dynamo PTQ
  call may need adjustment on the live runtime. Mitigated: the pure config/predicate helpers
  are version-independent and locally tested; only the thin `compile_tensorrt` apply glue is
  Colab-tuned, and FP16 `+trt` works without modelopt as the fallback number.
- **Deformable MSDA unsupported** — expected; engine build fails → `notes`, never fatal.
- **INT8 mAP@640 accuracy drop** — INT8 is lossy; calibration on the seed=42 subset and the
  mixed (head-FP16) design protect accuracy. `--map` validates; a large drop is flagged in
  `notes`, and `+trt` (FP16) is the accuracy-safe deployable fallback.
