# One-stage dense detectors (Pacome K.)

This sub-project benchmarks and optimizes three single-stage dense
detection models on an NVIDIA T4 GPU (via [Modal](https://modal.com)):

- **RetinaNet R50** -- torchvision, anchor-based, focal loss (ICCV 2017)
- **FCOS R50** -- torchvision, anchor-free, centerness head (ICCV 2019)
- **EfficientDet D4** -- effdet, BiFPN + MBConv (CVPR 2020)

Headline result: **x3.57** EfficientDet (`torchscript_fp16`),
**x2.29** RetinaNet (`compile_fp16`), **x2.13** FCOS (`compile_fp16`)
on COCO val2017 (2 000 images, batch=1), all with AP preserved within
0.7 % of the FP32 baseline. The full discussion is in the team report
[`docs/onestage/report.md`](../../docs/onestage/report.md).

---

## Layout

This sub-project is self-contained under five sub-folders of the
repo root, none of which collide with the other families:

```
models/onestage/        model wrappers (load/preprocess/collate/postprocess)
optim/onestage/         optimization toolbox (FP16 / TS / compile / TRT / zones / runner)
utils/onestage/         benchmark, COCO loader, MAP eval, torch.profiler + NVTX wrappers
results/onestage/       per-pair JSON / CSV from the bulk run (Run #3)
outputs/onestage/       per-best-variant torch.profiler artifacts (focused profile)
docs/onestage/          final report, run history, design doc, figures
```

The three entry-point scripts also live inside this folder:

```
models/onestage/modal_runner.py     # bulk: 1 isolated T4 container per (model, variant) pair
models/onestage/modal_profile.py    # focused profiling on each model's best variant
models/onestage/modal_test_env.py   # environment sanity check
```

## Requirements

- Python **3.11+** (3.13 in the Modal image)
- NVIDIA GPU with CUDA 12+ for local runs (TensorRT variants need Turing or newer, CC >= 7.0)
- A Modal account for the cloud entry points (https://modal.com)

## Installation

From the **repository root**:

```bash
# everything (pip deps + dirs + COCO val2017 download, ~1.1 GB)
python models/onestage/setup.py

# variations
python models/onestage/setup.py --skip-deps   # if env is already set up
python models/onestage/setup.py --skip-coco   # if COCO is already on disk
python models/onestage/setup.py --coco-root /shared/coco  # custom path
```

The pip dependencies are listed in
[`requirements.txt`](requirements.txt). They install cleanly side by
side with the team's other family deps (no version pin conflict with
the rest of the repo).

## Running on Modal (T4)

All Modal commands must be issued from the **repository root** because
the scripts mount the current working directory into the container.

```bash
# 0. (one-time) authenticate modal
modal token new

# 1. validate the Modal image -- builds and runs nsys + torch + TRT
modal run models/onestage/modal_test_env.py

# 2. bulk run: 3 models x 13 variants = 39 isolated containers in parallel
modal run --detach models/onestage/modal_runner.py

# 3. focused profile on each model's best variant
modal run --detach models/onestage/modal_profile.py
```

Selective runs:

```bash
modal run models/onestage/modal_runner.py --models retinanet_r50,fcos_r50
modal run models/onestage/modal_runner.py --variants baseline,fp16,zone_trt_fp16
modal run models/onestage/modal_profile.py --profilers torch
```

Fetching results from the Modal Volume:

```bash
modal volume get dsai2026 results/<run_id> ./results/onestage/
modal volume get dsai2026 profile/<run_id> ./outputs/onestage/
```

## Running locally (single CUDA GPU)

For a single (model, variant) pair without Modal:

```python
import importlib
from pycocotools.coco import COCO
from optim.onestage import (
    OptimizationRunner, RunConfig, ModelSpec, detect,
    FULL_VARIANTS, DEFAULT_VARIANTS,
)
from utils.onestage.data_loader import load_profiling_data, load_eval_data

mod   = importlib.import_module("models.onestage.retinanet_r50")
mspec = ModelSpec("retinanet_r50", mod, "torchvision", has_map=True)

profile_data        = load_profiling_data("datasets/coco/val2017",
                                          "datasets/coco/annotations/instances_val2017.json")
eval_data, _        = load_eval_data("datasets/coco/val2017",
                                     "datasets/coco/annotations/instances_val2017.json")
coco                = COCO("datasets/coco/annotations/instances_val2017.json")

caps                = detect()
config              = RunConfig(device="cuda",
                                compile_backend=caps.compile_backend,
                                trt_available=caps.flags["tensorrt"])
runner              = OptimizationRunner(profile_data, eval_data, coco, config,
                                         run_subdir="results/onestage/local")

variants            = {v.name: v for v in (*DEFAULT_VARIANTS, *FULL_VARIANTS)}
runner.run_model(mspec, [variants["compile_fp16"]])
```

## Profiling tools used

| Tool | Methodology | Files |
|---|---|---|
| `torch.profiler` | CPU + CUDA timeline, ops table, memory, `tensorboard_trace_handler` export | [`utils/onestage/pytorch_profiler.py`](../../utils/onestage/pytorch_profiler.py) + [`modal_profile.py`](modal_profile.py) |
| `ModuleBenchmark` (CUDA Events) | per-leaf-module mean / std / min / max | [`utils/onestage/benchmark.py`](../../utils/onestage/benchmark.py) |
| NVIDIA Nsight Systems (NVTX-annotated) | low-level system timeline | [`utils/onestage/nsight_profiler.py`](../../utils/onestage/nsight_profiler.py) |

The CUDA-Events methodology feeds the per-model leaf-module bar charts
in `docs/onestage/figures/modules_baseline_*.png`. The `torch.profiler`
operation tables feed the per-model ops-savings figures
`docs/onestage/figures/ops_savings_*.png` and the cross-model
accelerable-op ranking in
[`docs/onestage/figures/cross_model_category_ranking.png`](../../docs/onestage/figures/cross_model_category_ranking.png).

## Optimization variants catalogued

| Variant | What it does |
|---|---|
| `baseline` | FP32, no compilation |
| `fp16` | autocast FP16 (Tensor Cores), no graph |
| `torchscript` | jit.script/trace + freeze + optimize_for_inference (Conv+BN+ReLU fusion) |
| `compile` | torch.compile + Inductor backend (Triton fusion) |
| `cudagraphs` | torch.compile + cudagraphs backend (kernel-launch overhead removal) |
| `compile_fp16`, `cudagraphs_fp16`, `torchscript_fp16` | the FP16-paired versions |
| `trt_fp16` | full-model TensorRT FP16 |
| `zone_*` | zone-isolated variants (static backbone+FPN+heads, NMS stays eager) |
| `zone_trt_folded` | constant-fold (jit.freeze) **then** TRT -- clean BiFPN path |
| `zone_trt_int8` | scaffolding for INT8 PTQ (requires `nvidia-modelopt`) |
| `mixed_trt_bb__cudagraphs_rest` | TRT on backbone + cudagraphs on the rest |

Per-model best variant (Run #3): `compile_fp16` on RetinaNet/FCOS,
`torchscript_fp16` on EfficientDet. See the report Section 5 for the
full table.

## Project conventions

- All identifiers, comments, docstrings and printed messages are in English.
- ASCII-only source files (no decorative Unicode).
- Each optimization variant is built lazily and isolated inside its own
  Modal container -- failures are recorded but never propagate.
- The repo root files (root `README.md`, root `.gitignore`, `main.py`)
  are left strictly untouched. Heavy profiling traces are filtered out
  by [`outputs/onestage/.gitignore`](../../outputs/onestage/.gitignore).
