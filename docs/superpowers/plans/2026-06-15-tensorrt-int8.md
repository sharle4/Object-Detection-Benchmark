# Technique #10 — TensorRT (`+trt`, `+trt-int8`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a TensorRT deployment lever (technique #10) to the DETR acceleration matrix: a FP16 engine (`+trt`) and an INT8-backbone + FP16-head engine (`+trt-int8`), via torch_tensorrt's dynamo backend with modelopt PTQ.

**Architecture:** One new lever module `tensorrt_compile.py` whose *pure* helpers (the INT8 backbone/head layer predicate, the modelopt config builder, the availability probes) are torch-free and locally unit-tested, and whose *apply* glue (`compile_tensorrt`, calibration loader, `ensure_torch_tensorrt`) is Colab-verified. It plugs into the existing single-source-of-truth config plumbing (`op_configs.build_config_model` + `KNOWN_CONFIGS`, `run_matrix.BASE_CONFIGS`) exactly like the other techniques, plus a `verify_trt.py` Colab verifier.

**Tech Stack:** Python 3.12 (Colab) / 3.14 (local), torch ~2.10+cu128 (Colab runtime), `torch-tensorrt` (dynamo IR), `nvidia-modelopt` (INT8 PTQ), pytest (local). Local env has no torch — the local bar is `py_compile` + the torch-free unit tests.

**Project convention (overrides the skill's per-task commits):** *one commit per technique*. Do TDD step-by-step, but make a **single implementation commit** at the end of Task 6 (the spec and this plan are their own commits). Force-add docs (`git add -f`, `docs/superpowers` is gitignored but tracked).

---

## File Structure

| File | Responsibility |
|------|----------------|
| `optim/detr_acceleration/tensorrt_compile.py` (create) | Lever: availability probes, INT8 layer predicate + modelopt config builder (pure), calibration loader + `compile_tensorrt` apply glue (Colab) |
| `optim/detr_acceleration/tests/test_tensorrt_compile.py` (create) | Torch-free unit tests for the predicate, config builder, probes |
| `optim/detr_acceleration/op_configs.py` (modify) | `KNOWN_CONFIGS` += `+trt`,`+trt-int8`; `build_config_model` branch |
| `optim/detr_acceleration/run_matrix.py` (modify) | `BASE_CONFIGS` += `+trt`,`+trt-int8`; `backend="tensorrt"` |
| `optim/detr_acceleration/tests/test_op_configs.py` (modify) | Assert the two new configs are known |
| `optim/detr_acceleration/verify_trt.py` (create) | Colab verifier: install verdict, FP16/INT8 bench, deployable mAP@640 |
| `utils/notebooks/05_run_optim_experiments.ipynb` (modify) | Setup pip line + a `### Technique #10 — TensorRT` section |

---

## Task 1: Pure helpers + availability probes (`tensorrt_compile.py`)

**Files:**
- Create: `optim/detr_acceleration/tensorrt_compile.py`
- Test: `optim/detr_acceleration/tests/test_tensorrt_compile.py`

- [ ] **Step 1: Write the failing tests**

Create `optim/detr_acceleration/tests/test_tensorrt_compile.py`:

```python
"""Torch-free unit tests for tensorrt_compile pure helpers (local bar)."""
from optim.detr_acceleration.tensorrt_compile import (
    build_modelopt_quant_config,
    int8_layer_filter,
    modelopt_available,
    tensorrt_available,
)


def test_int8_layer_filter_backbone_is_int8():
    assert int8_layer_filter("model.backbone")
    assert int8_layer_filter("model.backbone.conv_encoder.model.embedder.convolution")


def test_int8_layer_filter_head_is_fp16():
    assert not int8_layer_filter("model.encoder.layers.0.self_attn.out_proj")
    assert not int8_layer_filter("model.decoder.layers.5")
    assert not int8_layer_filter("class_labels_classifier")
    assert not int8_layer_filter("bbox_predictor")


def test_int8_layer_filter_prefix_dot_guard():
    # a sibling whose name merely starts with the prefix string must NOT match
    assert not int8_layer_filter("model.backbone_extra.conv")


def test_build_modelopt_quant_config_disables_non_backbone():
    names = ["model.backbone.conv1", "model.encoder.layer0", "bbox_predictor"]
    cfg = build_modelopt_quant_config(names)
    qc = cfg["quant_cfg"]
    assert qc["model.encoder.layer0*"]["enable"] is False
    assert qc["bbox_predictor*"]["enable"] is False
    # backbone module is left on the default (INT8) path — no disable entry
    assert "model.backbone.conv1*" not in qc


def test_build_modelopt_quant_config_has_default_int8_spec():
    cfg = build_modelopt_quant_config([])
    assert "quant_cfg" in cfg and "algorithm" in cfg


def test_availability_probes_return_bool_without_raising():
    assert isinstance(tensorrt_available(), bool)
    assert isinstance(modelopt_available(), bool)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `python -m pytest optim/detr_acceleration/tests/test_tensorrt_compile.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'optim.detr_acceleration.tensorrt_compile'`.

- [ ] **Step 3: Create `tensorrt_compile.py` with the pure helpers + probes**

Create `optim/detr_acceleration/tensorrt_compile.py` with this content (the apply glue is added in Task 2; write the whole docstring now):

```python
"""TensorRT deployment lever — DETR accel technique #10 (+trt, +trt-int8).

The roadmap's deployment angle: graph capture + per-shape-tuned tensor-core
kernels. On a T4 the sweet spot is a MIXED engine — INT8 backbone (INT8 tensor
cores ~2x FP16) + FP16 head (LayerNorm/softmax stay FP16). Two configs:

  +trt       torch_tensorrt dynamo, static 640x640 engine, FP16. The foundation
             and the accuracy-safe fallback if INT8 calibration is fiddly.
  +trt-int8  INT8 backbone + FP16 head, COCO-calibrated via NVIDIA TensorRT
             Model-Optimizer (modelopt) PTQ. The deployable number.

Backend choice: torch_tensorrt (dynamo IR) reuses the torch.compile scaffold and
tolerates HF DETR graph breaks (unsupported subgraphs fall back to eager). If no
torch_tensorrt wheel exists for Colab's bleeding-edge torch, pivot to ONNX export
+ trtexec (the documented fallback — not built here).

Scope: detr / conditional / dab. Deformable's MultiScaleDeformableAttention is a
custom CUDA op TRT cannot lower without a plugin -> the engine build fails and
the config records the failure in `notes` (never fatal), like every other config.

mAP: the engine is static 640x640, so accuracy is validated as a separate
"deployable mAP@640" metric (eval images forced to 640x640) — NOT directly
comparable to the team's native ~800px mAP.

Pure helpers (int8_layer_filter / build_modelopt_quant_config / *_available) are
torch-free and locally unit-tested; the apply glue (compile_tensorrt,
make_calibration_loader, ensure_torch_tensorrt) imports torch/torch_tensorrt/
modelopt lazily and is Colab-verified. The exact modelopt PTQ schema is
bleeding-edge and may need live tuning on Colab — the pure partition logic does
not, which is why it carries the test coverage.
"""
from __future__ import annotations

import copy
from typing import Dict, Iterable, List

BACKBONE_PREFIX = "model.backbone"


def int8_layer_filter(name: str, *, backbone_prefix: str = BACKBONE_PREFIX) -> bool:
    """True -> quantize this module to INT8 (it is in the backbone);
    False -> keep it FP16 (encoder/decoder/heads/everything else).

    The single source of truth for what "mixed" means. Uses an exact-or-dotted
    prefix match so a sibling like `model.backbone_extra` does NOT count as
    backbone.
    """
    return name == backbone_prefix or name.startswith(backbone_prefix + ".")


def build_modelopt_quant_config(
    module_names: Iterable[str],
    *,
    backbone_prefix: str = BACKBONE_PREFIX,
    base_cfg: Dict | None = None,
) -> Dict:
    """Assemble a modelopt quant config: INT8 on backbone modules, disabled
    (-> FP16) on everything else.

    Pure over an iterable of qualified module names. `base_cfg` defaults to a
    minimal INT8 weight/input spec so this is testable without modelopt
    installed; on Colab pass modelopt's INT8_DEFAULT_CFG. Non-backbone modules
    get an explicit `{"enable": False}` wildcard entry; backbone modules are
    left on the base (INT8) path. The exact modelopt schema is bleeding-edge —
    if a Colab run rejects it, only this builder + compile_tensorrt change; the
    partition logic (int8_layer_filter) is what the tests pin down.
    """
    cfg = copy.deepcopy(base_cfg) if base_cfg else {
        "quant_cfg": {
            "*weight_quantizer": {"num_bits": 8, "axis": 0},
            "*input_quantizer": {"num_bits": 8, "axis": None},
        },
        "algorithm": "max",
    }
    qc = cfg.setdefault("quant_cfg", {})
    for name in module_names:
        if not int8_layer_filter(name, backbone_prefix=backbone_prefix):
            qc[f"{name}*"] = {"enable": False}
    return cfg


def tensorrt_available() -> bool:
    """Is torch_tensorrt importable?"""
    import importlib.util

    try:
        return importlib.util.find_spec("torch_tensorrt") is not None
    except (ImportError, ValueError):
        return False


def modelopt_available() -> bool:
    """Is modelopt's quantization module importable (needed for +trt-int8)?"""
    import importlib.util

    try:
        return importlib.util.find_spec("modelopt.torch.quantization") is not None
    except (ImportError, ValueError):
        return False
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `python -m pytest optim/detr_acceleration/tests/test_tensorrt_compile.py -v`
Expected: PASS (6 passed).

---

## Task 2: Apply glue — `ensure_torch_tensorrt`, calibration loader, `compile_tensorrt`

**Files:**
- Modify: `optim/detr_acceleration/tensorrt_compile.py` (append)

These import torch/torch_tensorrt/modelopt lazily; the local bar is `py_compile` (they only *run* on Colab).

- [ ] **Step 1: Append the apply glue to `tensorrt_compile.py`**

```python
def ensure_torch_tensorrt(*, quiet: bool = True) -> bool:
    """Best-effort pip-install of torch_tensorrt matched to the runtime torch.

    Returns availability. Colab setup also installs it; this is the in-code
    guard so a missing wheel degrades to a recorded `notes` failure rather than
    a hard crash. If this returns False, the ONNX->trtexec fallback is the pivot
    (see module docstring).
    """
    if tensorrt_available():
        return True
    import importlib
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "pip", "install", "torch-tensorrt"]
    if quiet:
        cmd.append("-q")
    try:
        subprocess.run(cmd, check=True)
    except Exception:  # noqa: BLE001
        return False
    importlib.invalidate_caches()
    return tensorrt_available()


def make_calibration_loader(n: int = 128, size: int = 640) -> List:
    """Up to `n` size x size calibration tensors from the team's seed=42 COCO
    subset, on the active device. Used as modelopt's PTQ calibration set.

    Defensive about the dataset element shape (tuple/list/dict/tensor) because
    coco_loader is regenerated on Colab and not importable locally.
    """
    import torch
    import torch.nn.functional as F

    from utils.coco_loader import get_coco_val_subset

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = get_coco_val_subset(n_images=n)
    tensors: List = []
    for i in range(min(n, len(ds))):
        item = ds[i]
        if isinstance(item, (tuple, list)):
            t = item[0]
        elif isinstance(item, dict):
            t = item.get("pixel_values", next(iter(item.values())))
        else:
            t = item
        if t.dim() == 3:
            t = t.unsqueeze(0)
        if tuple(t.shape[-2:]) != (size, size):
            t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
        tensors.append(t.to(dev))
    return tensors


def _quantize_int8(model, calib_loader, *, backbone_prefix: str = BACKBONE_PREFIX):
    """Insert modelopt INT8 fake-quant on the backbone, calibrate, return model."""
    import modelopt.torch.quantization as mtq

    base_cfg = getattr(mtq, "INT8_DEFAULT_CFG", None)
    names = [n for n, _ in model.named_modules()]
    cfg = build_modelopt_quant_config(names, backbone_prefix=backbone_prefix, base_cfg=base_cfg)

    def forward_loop(m):
        for x in calib_loader:
            m(x)

    mtq.quantize(model, cfg, forward_loop)
    return model


def compile_tensorrt(model, *, sample_input, precision: str = "fp16",
                     calib_loader=None, backbone_prefix: str = BACKBONE_PREFIX):
    """Build a static-640 TensorRT engine for `model` via torch_tensorrt dynamo.

    precision="fp16": FP16 tensor cores ({float16, float32}).
    precision="int8": modelopt PTQ (backbone INT8, head FP16) then compile with
                      INT8 enabled; requires calib_loader.
    Returns a module callable exactly like `model` (benchmark_inference and
    detr_adapter consume it unchanged).
    """
    import torch
    import torch_tensorrt

    if precision == "int8":
        if calib_loader is None:
            raise ValueError("precision='int8' requires calib_loader")
        model = _quantize_int8(model, calib_loader, backbone_prefix=backbone_prefix)
        enabled = {torch.int8, torch.float16, torch.float32}
    else:
        enabled = {torch.float16, torch.float32}

    return torch_tensorrt.compile(
        model,
        ir="dynamo",
        inputs=[sample_input],
        enabled_precisions=enabled,
        truncate_double=True,
    )
```

- [ ] **Step 2: Byte-compile the module (local syntax bar)**

Run: `python -m py_compile optim/detr_acceleration/tensorrt_compile.py`
Expected: no output, exit 0.

- [ ] **Step 3: Re-run the unit tests (apply glue must not break the pure imports)**

Run: `python -m pytest optim/detr_acceleration/tests/test_tensorrt_compile.py -v`
Expected: PASS (6 passed) — the lazy torch imports keep the module importable without torch.

---

## Task 3: Wire `+trt` / `+trt-int8` into the config plumbing

**Files:**
- Modify: `optim/detr_acceleration/op_configs.py:29-36` (`KNOWN_CONFIGS`) and the `build_config_model` branch chain (before the final `raise`, after the `+superfast` branch at `:201-205`)
- Modify: `optim/detr_acceleration/run_matrix.py:47-54` (`BASE_CONFIGS`) and the backend selection at `:192-197`
- Modify: `optim/detr_acceleration/tests/test_op_configs.py`

- [ ] **Step 1: Add the failing drift test**

In `optim/detr_acceleration/tests/test_op_configs.py`, append:

```python
def test_trt_configs_are_known():
    assert "+trt" in KNOWN_CONFIGS
    assert "+trt-int8" in KNOWN_CONFIGS
    assert "+trt" in BASE_CONFIGS
    assert "+trt-int8" in BASE_CONFIGS
```

- [ ] **Step 2: Run it to verify it fails**

Run: `python -m pytest optim/detr_acceleration/tests/test_op_configs.py::test_trt_configs_are_known -v`
Expected: FAIL — `+trt` not in `KNOWN_CONFIGS` / `BASE_CONFIGS`.

- [ ] **Step 3: Add the configs to `KNOWN_CONFIGS`**

In `optim/detr_acceleration/op_configs.py`, change the `KNOWN_CONFIGS` tail:

```python
    "+compile", "+compile+amp", "+compile+amp-backbone",
    "+superfast",
    "+trt", "+trt-int8",
]
```

- [ ] **Step 4: Add the `build_config_model` branch**

In `optim/detr_acceleration/op_configs.py`, immediately before `raise ValueError(f"unknown config: {config}")`, insert:

```python
    if config in ("+trt", "+trt-int8"):
        from optim.detr_acceleration.tensorrt_compile import (
            compile_tensorrt,
            make_calibration_loader,
        )

        if config == "+trt":
            bm = compile_tensorrt(m, sample_input=x, precision="fp16")
            return bm, "fp16", "tensorrt fp16", (
                "torch_tensorrt dynamo, static 640x640 engine, fp16 tensor cores "
                "(deployable number; mAP validate at 640)"
            )
        calib = make_calibration_loader(n=128)
        bm = compile_tensorrt(m, sample_input=x, precision="int8", calib_loader=calib)
        return bm, "int8/fp16(mixed)", "tensorrt int8-backbone+fp16-head", (
            "modelopt PTQ: backbone INT8, head FP16; calib=128 COCO imgs; "
            "deployable mAP@640 (not comparable to native-800 mAP)"
        )
```

- [ ] **Step 5: Add the configs to `run_matrix.BASE_CONFIGS` and the backend label**

In `optim/detr_acceleration/run_matrix.py`, change the `BASE_CONFIGS` tail:

```python
    "+compile", "+compile+amp", "+compile+amp-backbone",
    "+superfast",
    "+trt", "+trt-int8",
]
```

And change the backend selection block (currently `if "+compile" in config: ... elif config == "+superfast": ... else: ...`) to:

```python
                if "+compile" in config:
                    backend = "inductor"
                elif "+trt" in config:
                    backend = "tensorrt"
                elif config == "+superfast":
                    backend = "mixed"  # eager amp backbone + inductor head
                else:
                    backend = "eager"
```

- [ ] **Step 6: Run the config tests to verify they pass**

Run: `python -m pytest optim/detr_acceleration/tests/test_op_configs.py -v`
Expected: PASS (all, incl. `test_trt_configs_are_known` and the existing `⊆ KNOWN_CONFIGS` / no-duplicate guards).

- [ ] **Step 7: Byte-compile the two modified modules**

Run: `python -m py_compile optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py`
Expected: no output, exit 0.

---

## Task 4: `verify_trt.py` Colab verifier

**Files:**
- Create: `optim/detr_acceleration/verify_trt.py`

Local bar: `py_compile`. Runs only on Colab.

- [ ] **Step 1: Create `verify_trt.py`**

```python
"""Colab verifier for TensorRT (technique #10, +trt / +trt-int8).

Prints the install verdict (torch_tensorrt + modelopt), benches baseline FP32 vs
+trt (FP16) and, with --int8, +trt-int8 (INT8 backbone + FP16 head) using the
Part 1 protocol on the report-protocol 640x640 input. With --map, reports
deployable mAP@640 (eval images forced to 640x640 — a SEPARATE metric, not
comparable to the team's native ~800px mAP).

Honest when a backend is unavailable: prints the pip line and the ONNX->trtexec
fallback pointer instead of crashing.

Usage on Colab (after utils/*.py Export cells; install torch-tensorrt + modelopt):
    python -m optim.detr_acceleration.verify_trt detr_r50
    python -m optim.detr_acceleration.verify_trt detr_r50 --int8 --map
"""
from __future__ import annotations

import sys

MAP_DROP_TOL = 0.3


def _bench(model, x):
    from utils.loop_bench import benchmark_inference

    return benchmark_inference(model, x, n_warmup=50, n_iters=1000)


def _deployable_map_640(model_name, config, x, size=640):
    """Deployable mAP@640: wrap the engine so any eval image is resized to
    size x size before the forward, then run the team mAP over the subset."""
    import torch
    import torch.nn.functional as F

    from utils.coco_eval import detr_adapter, evaluate_map
    from utils.coco_loader import get_coco_val_subset

    from optim.detr_acceleration.op_configs import build_config_model

    engine = build_config_model(model_name, config, x)[0]

    class _Resized(torch.nn.Module):
        def __init__(self, eng):
            super().__init__()
            self.eng = eng

        def forward(self, pixel_values, *a, **k):
            if tuple(pixel_values.shape[-2:]) != (size, size):
                pixel_values = F.interpolate(
                    pixel_values, size=(size, size), mode="bilinear", align_corners=False
                )
            return self.eng(pixel_values)

    ds = get_coco_val_subset(n_images=2000)
    return evaluate_map(_Resized(engine), ds, output_adapter=detr_adapter)["mAP"]


def verify(model_name: str, run_int8: bool, run_map: bool) -> None:
    from optim.detr_acceleration.op_configs import build_config_model, get_input
    from optim.detr_acceleration.tensorrt_compile import (
        modelopt_available,
        tensorrt_available,
    )

    print(f"\n========== {model_name}  (TensorRT, technique #10) ==========")
    print(f"[deps] torch_tensorrt={tensorrt_available()}  modelopt={modelopt_available()}")
    if not tensorrt_available():
        print("  torch_tensorrt unavailable. Try:")
        print("    pip install torch-tensorrt   (must match the runtime torch)")
        print("  If no wheel exists for this torch, use the ONNX->trtexec fallback.")
        return

    x, src = get_input()
    print(f"[input] {src}  shape={tuple(x.shape)}")

    base = _bench(build_config_model(model_name, "baseline", x)[0], x)
    print(f"[baseline fp32] p50={base['p50']:.2f}ms fps={base['fps']:.1f}")

    configs = ["+trt"] + (["+trt-int8"] if run_int8 else [])
    for config in configs:
        try:
            bm, _prec, _opt, notes = build_config_model(model_name, config, x)
            lat = _bench(bm, x)
            sp = base["p50"] / lat["p50"]
            print(f"[{config:10s}] p50={lat['p50']:.2f}ms fps={lat['fps']:.1f}  "
                  f"({sp:.3f}x vs baseline)  {notes}")
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            print(f"[{config:10s}] FAILED -> {type(e).__name__}: {e}")

    if run_map:
        print("[mAP] deployable mAP@640 (eval forced to 640x640) - slow...")
        for config in configs:
            try:
                m = _deployable_map_640(model_name, config, x)
                print(f"[mAP@640] {config}: {m:.4f}")
            except Exception:  # noqa: BLE001
                import traceback

                traceback.print_exc()


def main(argv):
    import torch

    if not torch.cuda.is_available():
        print("WARNING: CUDA not available - TensorRT needs a GPU; numbers not comparable.")
    run_int8 = "--int8" in argv
    run_map = "--map" in argv
    models = [a for a in argv[1:] if not a.startswith("--")] or ["detr_r50"]
    for name in models:
        try:
            verify(name, run_int8=run_int8, run_map=run_map)
        except Exception:  # noqa: BLE001
            import traceback

            print(f"[FAIL] {name}:")
            traceback.print_exc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
```

- [ ] **Step 2: Byte-compile the verifier**

Run: `python -m py_compile optim/detr_acceleration/verify_trt.py`
Expected: no output, exit 0.

---

## Task 5: Notebook 05 — setup install + a Technique #10 section

**Files:**
- Modify: `utils/notebooks/05_run_optim_experiments.ipynb`

Per CLAUDE.md: edit notebook JSON with the **Write tool or a Python script** (never a shell heredoc — it mangles escapes). Do the **clean-base dance** at commit time (Task 6) so Colab run-outputs don't pollute the commit.

- [ ] **Step 1: Locate the prereq/setup install cell and the technique sections**

Run: `python -m json.tool utils/notebooks/05_run_optim_experiments.ipynb > NUL && echo VALID`
Expected: `VALID` (baseline: the notebook is valid JSON before editing).

Then read the cells to find (a) the pip-install/setup cell and (b) where the per-technique sections live (search for `verify_superfast` / `verify_cudnn_bench`), so the new section is inserted in run order and the install line joins the existing pip line.

- [ ] **Step 2: Add the install + section via a Python edit script**

Write a small script `scratch_nb_edit.py` (delete after) that loads the notebook JSON, appends `torch-tensorrt nvidia-modelopt` to the existing optim pip-install cell (or adds a clearly-commented install cell near setup), and inserts two cells after the `verify_superfast` section:

- a markdown cell:
  ```
  ### Technique #10 — TensorRT (+trt / +trt-int8)
  Deployable number: torch_tensorrt dynamo, static 640x640 engine. `+trt` = FP16;
  `+trt-int8` = INT8 backbone + FP16 head (modelopt PTQ, COCO-calibrated).
  mAP is **deployable mAP@640** — a separate metric, not comparable to the
  team's native ~800px mAP. Deformable's MSDA is unsupported (records a failure
  in notes). If no torch_tensorrt wheel exists for this torch, use ONNX→trtexec.
  ```
- a code cell (build cell source as a **list of plain lines**, no `\n`-in-f-string; defensively re-derive `PROJECT_ROOT` per CLAUDE.md):
  ```python
  !pip -q install torch-tensorrt nvidia-modelopt
  !python -m optim.detr_acceleration.verify_trt detr_r50 conditional_detr_r50 dab_detr_r50 --int8
  ```

Run: `python scratch_nb_edit.py`
Expected: prints the cells added, writes the notebook back.

- [ ] **Step 3: Validate the notebook JSON**

Run: `python -m json.tool utils/notebooks/05_run_optim_experiments.ipynb > NUL && echo VALID`
Expected: `VALID`.

- [ ] **Step 4: Remove the scratch script**

Run: `del scratch_nb_edit.py` (Windows) — it must not be committed.

---

## Task 6: Final local verification + single technique commit

**Files:** none (verification + commit)

- [ ] **Step 1: Run the full local test suite for the optim package**

Run: `python -m pytest optim/detr_acceleration/tests/ -v`
Expected: PASS — `test_tensorrt_compile.py` (6), `test_op_configs.py` (incl. the new `test_trt_configs_are_known` + drift/no-dup guards), and the existing `test_run_matrix` / `test_profile_ops` all green.

- [ ] **Step 2: Byte-compile every touched module**

Run: `python -m py_compile optim/detr_acceleration/tensorrt_compile.py optim/detr_acceleration/verify_trt.py optim/detr_acceleration/op_configs.py optim/detr_acceleration/run_matrix.py`
Expected: no output, exit 0.

- [ ] **Step 3: Commit the technique (single commit; clean-base dance for the notebook)**

Back up the working-tree notebook, re-apply the edit script to the `git show HEAD:` version so run-outputs don't enter the commit, stage code + the clean notebook, commit, then restore the working-tree notebook (per CLAUDE.md). Stage:

```bash
git add optim/detr_acceleration/tensorrt_compile.py \
        optim/detr_acceleration/verify_trt.py \
        optim/detr_acceleration/op_configs.py \
        optim/detr_acceleration/run_matrix.py \
        optim/detr_acceleration/tests/test_tensorrt_compile.py \
        optim/detr_acceleration/tests/test_op_configs.py
# + the cleaned utils/notebooks/05_run_optim_experiments.ipynb
git commit -m "feat(optim): technique #10 TensorRT (+trt fp16, +trt-int8 mixed via modelopt PTQ)"
```

Expected: one commit containing the lever module, verifier, config wiring, tests, and the cleaned notebook.

---

## Self-Review notes (spec coverage)

- Spec "two configs" → Task 3 (`+trt`, `+trt-int8`). ✓
- Spec "pure helpers locally tested" → Task 1 (`int8_layer_filter`, `build_modelopt_quant_config`, probes). ✓
- Spec "compile_tensorrt / modelopt PTQ / calibration loader / ensure_torch_tensorrt" → Task 2. ✓
- Spec "matrix wiring, skip profile_ops, backend=tensorrt" → Task 3 (BASE_CONFIGS + KNOWN_CONFIGS only; PROFILED_CONFIGS untouched). ✓
- Spec "verify_trt with install verdict + deployable mAP@640" → Task 4. ✓
- Spec "notebook setup install + section" → Task 5. ✓
- Spec "graceful failure (Deformable MSDA, missing wheel)" → try/except in `build_config_model` (matrix) + verifier dep verdict. ✓
- Spec "torch.compile no code change" → not in plan (re-run only). ✓
- Project convention "one commit per technique" → Task 6 single commit. ✓
```

**Risk carried into execution:** the modelopt PTQ schema (`build_modelopt_quant_config` output + the `mtq.quantize` call in `_quantize_int8`) is bleeding-edge and may need adjustment on the live Colab runtime; the pure partition logic and the FP16 `+trt` path are the de-risked core.
