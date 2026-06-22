# DETR-family baseline benchmark scripts — design

**Date:** 2026-05-13
**Owner:** Antoine (P5)
**Status:** approved, ready for implementation plan

## Goal

Produce a reproducible single-image latency + COCO val2017 mAP benchmark for each of the 5 DETR-family detectors already loadable under `models/detr/<model>/load.py`, on Colab T4 with batch size 1. Output a single CSV that the distillation work (P5) and later cross-team comparisons can build on.

## Non-goals

- Training. These are inference benchmarks.
- Quantization / compilation / TensorRT — that lives in `optim/`, future work.
- Multi-GPU, batch > 1, FP16 — protocol is fixed at batch=1, FP32, single T4 GPU.
- Cross-family detector comparison (torchvision, YOLO). Out of scope here; those teammates own their own benches.

## Inputs (already-shipped utilities to reuse, unchanged)

- `utils/loop_bench.py::benchmark_inference(model, input_tensor, n_warmup=50, n_iters=1000) -> dict` — returns `mean_ms, std_ms, p50, p95, p99, fps, n_iters, device`. Uses `torch.cuda.Event`, `torch.cuda.synchronize()`, `torch.inference_mode()`. Matches the mandatory protocol; no changes needed.
- `utils/coco_loader.py::get_fixed_image() -> torch.Tensor` — canonical `(1, 3, H, W)` image (index 0 of the seed=42 subset). The same tensor for all 5 models — critical for cross-model latency comparability.
- `utils/coco_loader.py::get_coco_val_subset(n_images=2000) -> Dataset` — fixed seed=42, DETR-style preprocessed tensors (resize shortest side = 800, ImageNet-normalized).
- `utils/coco_eval.py::evaluate_map(model, dataset, output_adapter) -> dict` — returns `mAP, mAP_50, mAP_75, mAP_small, mAP_medium, mAP_large, n_predictions`. Uses pycocotools.
- `utils/coco_eval.py::detr_adapter` — reads `outputs.logits` (B, Q, C+1) + `outputs.pred_boxes` (B, Q, 4 cxcywh-normalized). Works unchanged for all 4 HF DETR models and for DN-DETR *after* the wrapper change below.

Per CLAUDE.md, the `utils/*.py` files are notebook-owned and not tracked in git; this work does not touch them.

## Layout

```
models/detr/
├── _bench_common.py             ← NEW: shared benchmark helper
├── run_all_baselines.py         ← NEW: runs 5 benches sequentially, aggregates JSONs → CSV
├── detr_r50/bench.py            ← NEW
├── deformable_detr_r50/bench.py ← NEW
├── conditional_detr_r50/bench.py← NEW
├── dab_detr_r50/bench.py        ← NEW
├── dn_detr_r50/bench.py         ← NEW
└── dn_detr_r50/load.py          ← MODIFIED: load_model() now returns an HF-shaped wrapper

results/distill/                 ← NEW directory
├── detr_r50.json
├── deformable_detr_r50.json
├── conditional_detr_r50.json
├── dab_detr_r50.json
├── dn_detr_r50.json
├── baseline_detr_family.csv     ← written by run_all_baselines.py
└── baseline_log.txt
```

## DN-DETR loader change

`dn_detr_r50/load.py` is modified so `load_model()` returns a thin `nn.Module` wrapper that gives DN-DETR the same call signature and output shape as the 4 HF DETR models. After this change, every downstream consumer (loop_bench, evaluate_map, detr_adapter) treats all 5 models identically.

Wrapper contract:
- `forward(pixel_values: torch.Tensor) -> SimpleNamespace(logits, pred_boxes)`
  - Internally builds `NestedTensor(pixel_values, mask=torch.zeros(B, H, W, dtype=torch.bool, device=...))`.
  - Calls the underlying DN-DETR model.
  - Returns `SimpleNamespace(logits=out["pred_logits"], pred_boxes=out["pred_boxes"])`.
- Wrapper subclasses `nn.Module` and holds the underlying model as a child module, so:
  - `next(wrapper.parameters()).device` works.
  - `sum(p.numel() for p in wrapper.parameters())` returns the full DN-DETR parameter count.
  - `wrapper.eval()` / `.cuda()` cascade correctly.

The existing `__main__` smoke block in `dn_detr_r50/load.py` is updated to match the new contract (call `model(x)` instead of `model(NestedTensor(...))`, print `logits.shape` / `pred_boxes.shape` like the HF loaders).

This is a contract change to a previously-shipped loader. It is intentional — the DETR-loader spec required `load_model() -> torch.nn.Module`, which is still satisfied; the change is in the *output* shape, which now matches the HF DETR family that consumers already assume.

## `_bench_common.py` — shared helper

Single public function:

```python
def run_bench(model_name: str, load_model: Callable[[], torch.nn.Module]) -> dict | None:
    """Run the mandatory benchmark protocol on one model.

    1. Load model, count params.
    2. Latency: get_fixed_image() → benchmark_inference(n_warmup=50, n_iters=1000).
    3. mAP:    get_coco_val_subset(n_images=2000) → evaluate_map(detr_adapter).
    4. Write results/distill/<model_name>.json.
    5. Append a block to results/distill/baseline_log.txt.
    6. Free CUDA memory.

    Returns the result dict, or None on failure (failure is logged, not raised).
    """
```

JSON schema written to `results/distill/<model_name>.json`:

```json
{
  "model": "<model_name>",
  "params_M": 41.5,
  "mAP": 0.420,
  "mAP_50": 0.625,
  "mAP_75": 0.443,
  "mAP_small": 0.205,
  "mAP_medium": 0.456,
  "mAP_large": 0.611,
  "n_predictions": 200000,
  "latency_mean_ms": 35.7,
  "latency_std_ms": 1.2,
  "latency_p50_ms": 35.5,
  "latency_p95_ms": 37.8,
  "latency_p99_ms": 39.1,
  "fps": 28.0,
  "n_iters": 1000,
  "device": "cuda:0",
  "timestamp": "2026-05-13T14:32:11Z"
}
```

Log block appended to `baseline_log.txt`:

```
=== 2026-05-13T14:32:11Z  model=detr_r50 ===
params: 41.5M
latency: mean=35.7ms std=1.2ms p50=35.5ms p95=37.8ms p99=39.1ms fps=28.0 (n_iters=1000, device=cuda:0)
mAP: 0.420  mAP_50: 0.625  mAP_75: 0.443  n_predictions: 200000
```

On failure, the log block records the traceback and `run_bench` returns `None`. The JSON file is **not** written on failure (so a stale JSON cannot mask a failed run).

## Per-model `bench.py` files

Each is identical except for the imports — fully boilerplate, no per-model logic:

```python
"""Baseline benchmark for <Model Name>. Mandatory protocol; see _bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.<model>.load import load_model

MODEL_NAME = "<model>"  # matches the directory name

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
```

Callable as `python -m models.detr.<model>.bench`, per the original requirement.

## `run_all_baselines.py`

```python
"""Run all 5 DETR-family baselines sequentially and aggregate to a CSV."""
```

Sequence:

1. Import the 5 `load_model` functions directly from each model's `load.py`. Do **not** import the per-model `bench.py` modules — that would re-run them at import time. The `(model_name, load_model)` list is defined explicitly in `run_all_baselines.py` (model names match the directory names, which are the same strings each `bench.py` passes to `run_bench`).
2. For each `(model_name, load_model)` pair, call `_bench_common.run_bench(...)`. Between models, run `gc.collect(); torch.cuda.empty_cache()` defensively (T4 has 16 GB but 5 large models in succession can fragment).
3. After all 5 attempts: read `results/distill/<model>.json` for every model that has one (skip failures), assemble rows, write `results/distill/baseline_detr_family.csv` with the required columns: `model, params_M, mAP, latency_mean_ms, latency_std_ms, latency_p95_ms, fps`.
4. Append a final summary block to `baseline_log.txt` listing which models succeeded / failed.

CSV row order: matches the declaration order in this file (so the canonical comparison reads top-to-bottom by model). No partial-CSV state: if `run_all_baselines.py` is interrupted, the per-model JSONs are the source of truth and a later invocation can rebuild the CSV. (No `--aggregate-only` flag — re-running just re-benches everything; protocol consistency over speed.)

## Error handling and recovery

- A failure in one bench (OOM, missing checkpoint, unexpected output shape) logs the traceback and is skipped; the other 4 still run.
- A re-run of `python -m models.detr.<model>.bench` overwrites that model's JSON. The next `run_all_baselines.py` invocation will pick up the fresh JSON.
- DN-DETR specifically requires `models/detr/dn_detr_r50/checkpoints/checkpoint.pth` to be present (see `models/detr/README.md`). If missing, `load_model()` raises and the bench is skipped with a clear log message.

## Reproducibility

- `seed=42` is already enforced by `get_coco_val_subset()` and `get_fixed_image()`. `_bench_common` calls `random.seed(42); np.random.seed(42); torch.manual_seed(42); torch.cuda.manual_seed_all(42)` at the start of `run_bench` for belt-and-suspenders.
- The fixed image is the *same* `(1, 3, H, W)` tensor across all 5 models — this is the property that makes the latency column directly comparable.

## CLI surface

Minimal — no flags. The mandatory protocol numbers (n_warmup=50, n_iters=1000, n_images=2000) are hard-coded constants at the top of `_bench_common.py` so they are visible in one place. If future work needs to vary them (e.g., a 100-image smoke pass for CI), expose flags then; don't pre-build them now.

## Local-env caveats

- The local Python env has no torch / transformers / pycocotools, so this code is not runnable locally.
- Local verification bar: every new file imports cleanly when its dependencies are stubbed, follows the project's style, and the JSON structure is internally consistent.
- Real runtime verification happens on Colab T4 in a later session.

## Out-of-scope considerations (deferred)

- Adding mAP_50 / mAP_75 / size-bucket columns to the CSV. The required CSV columns are fixed by the spec; the additional fields are in the per-model JSONs and can be added to the CSV later without re-benching.
- An `--aggregate-only` flag on `run_all_baselines.py`. Easy to add; not justified by current usage.
- Wrapping the 4 HF models in an analogous wrapper for symmetry. Pointless — they already match the contract.
