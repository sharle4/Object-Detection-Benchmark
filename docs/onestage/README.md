# Project documentation (`one-stage` family)

This folder gathers the deliverable documentation for the one-stage
dense detection family contributed by Pacome. It contains two
documents:

| File | Purpose |
|---|---|
| `README.md` *(this file)* | high-level overview, layout and run instructions |
| [`report.md`](report.md)  | the team report (final deliverable) |

The supporting figures are stored under [`figures/`](figures/) and are
referenced from `report.md`.

## What this sub-project does

We benchmark and optimise three single-stage dense detectors on a
T4 GPU, then break down the speed-ups at the operation level:

- **RetinaNet R50** (torchvision)
- **FCOS R50** (torchvision)
- **EfficientDet D4** (effdet)

For every model we measure an FP32 baseline, then we apply thirteen
optimisation variants (autocast FP16, TorchScript, `torch.compile`
with Inductor or CUDA Graphs, TensorRT FP16, zone-isolated versions of
the same, constant-fold + TRT, and a mixed TRT-backbone /
CUDA-Graphs-rest pipeline). The bulk benchmark is followed by a
focused profiling pass on each model's best variant.

The headline numbers, with COCO AP preserved within 0.7 % of the
baseline on the winning variant of each model:

| Model | Best variant | Speedup | COCO AP |
|---|---|---:|---:|
| EfficientDet D4 | `torchscript_fp16` | 3.57x | 0.4480 |
| RetinaNet R50   | `compile_fp16`     | 2.29x | 0.3774 |
| FCOS R50        | `compile_fp16`     | 2.13x | 0.3336 |

The detailed analysis lives in [`report.md`](report.md).

## Repository layout

The contribution is contained within five `onestage` sub-folders. No
file at the repository root is modified.

```
models/onestage/
    retinanet_r50.py, retinanet_r101.py
    fcos_r50.py
    efficientdet_d4.py, efficientdet_d5.py, efficientdet_d6.py
    modal_runner.py        bulk benchmark on Modal (1 container per pair)
    modal_profile.py       focused profiling on the best variant
    modal_test_env.py      Modal image validation
    cookbook.ipynb         local-run cookbook (load -> bench -> optimise -> compare)
    modal_cookbook.ipynb   Modal-launch cookbook (auth -> bulk -> profile -> fetch)
    setup.py               local initialisation (pip + COCO download)
    requirements.txt       pip dependencies
    README.md              code-tree entry point

optim/onestage/            optimisation toolbox + variant catalog + runner
utils/onestage/            benchmark, data loader, MAP eval, profilers
results/onestage/          per-pair JSON/CSV from the bulk run
outputs/onestage/          per-best-variant profiling artefacts
docs/onestage/             this directory (report, README, figures)
```

## Prerequisites

Local execution requires:

- Python 3.11 or newer (the Modal image uses 3.13)
- An NVIDIA GPU with CUDA 12 or newer (TensorRT variants need
  Turing or newer, compute capability 7.0 or above)

Cloud execution requires a [Modal](https://modal.com) account
(`pip install modal` then `modal token new`).

## Installation

The initialisation script downloads the COCO val2017 dataset (around
1.1 GB), installs the pip dependencies and creates the output
directories. From the repository root:

```bash
python models/onestage/setup.py
```

Useful options:

```bash
python models/onestage/setup.py --skip-deps    # if your environment is already set up
python models/onestage/setup.py --skip-coco    # if COCO is already on disk
python models/onestage/setup.py --coco-root /shared/coco
```

If you only want to install the dependencies:

```bash
pip install -r models/onestage/requirements.txt
```

## Running the benchmark

### Option A: notebook cookbook

For an end-to-end walkthrough that loads a model, runs the FP32
baseline, applies the best optimisation variant, generates the
comparison figure and writes the results JSON, open

[`models/onestage/cookbook.ipynb`](../../models/onestage/cookbook.ipynb)

in Jupyter. Every cell is annotated and the notebook runs on a single
CUDA GPU. A condensed version of the same workflow targeting Modal is
available at

[`models/onestage/modal_cookbook.ipynb`](../../models/onestage/modal_cookbook.ipynb).

### Option B: Modal scripts

The same pipeline can be driven from the command line. All commands
are issued from the repository root because the Modal scripts mount
the current working directory inside the container.

```bash
modal run models/onestage/modal_test_env.py                  # one-off image validation
modal run --detach models/onestage/modal_runner.py           # full bulk benchmark
modal run --detach models/onestage/modal_profile.py          # focused profile per model
```

Selective runs are supported:

```bash
modal run models/onestage/modal_runner.py --models retinanet_r50,fcos_r50
modal run models/onestage/modal_runner.py --variants baseline,fp16,zone_trt_fp16
modal run models/onestage/modal_profile.py --profilers torch
```

Results are written to the `dsai2026` Modal Volume and can be fetched
locally with:

```bash
modal volume get dsai2026 results/<run_id> ./results/onestage/
modal volume get dsai2026 profile/<run_id> ./outputs/onestage/
```

### Option C: Python API (local)

Programmatic execution of a single (model, variant) pair on a local
GPU is described in
[`models/onestage/README.md`](../../models/onestage/README.md) under
*Running locally*.

## Where results land

Two output trees are produced by a complete run.

`results/onestage/<run_id>/` from the bulk benchmark:

```
bench/<model>_<variant>.json    raw speed metrics (mean_ms, std_ms, fps, ...)
eval/<model>_<variant>.json     COCO AP scores
modules/<model>_<variant>.csv   per-leaf-module timings (baseline + FP16)
profiles/<model>_<variant>.csv  torch.profiler operation tables
results.csv, results_final.csv  aggregated summary
```

`outputs/onestage/<run_id>/` from the focused profile:

```
torch_<model>/ops_table.csv             operation-level torch.profiler table
torch_<model>/summary_cuda.txt          CUDA-sorted summary
torch_<model>/summary_by_module.txt     module-sorted summary
torch_<model>/summary_by_shape.txt      shape-grouped summary
torch_<model>/bench.json                speed metrics under the best variant
torch_<model>/tensorboard/              TensorBoard trace, excluded from git
```

A complete run, fully reproducible with the seed configured in
`utils/onestage/data_loader.py`, takes around 60 minutes on Modal T4
for the bulk pass and 15 minutes for the focused profile.

## Reading the report

The team report at [`report.md`](report.md) follows the structure
asked by the supervisor: contribution, model families, architecture-
specific building blocks, per-model bottlenecks, optimisation
experiments, cross-model analysis of the most accelerable operations,
opening toward an inference-friendly architecture, blockers and the
project roadmap. Each claim is backed by a figure in
[`figures/`](figures/) and by the raw data under `results/onestage/`
and `outputs/onestage/`.
