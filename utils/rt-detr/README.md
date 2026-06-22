# RT-DETR Profiling Suite

This folder contains the P6 RT-DETR benchmarking, profiling and optimisation entry points for the DSAI project.
The repository is organised by family with the requested layout:

```text
models/rt-detr/    # RT-DETR model registry and model-loading wrappers
optim/rt-detr/     # RT-DETR optimisation/export runtime code
output/rt-detr/    # Default generated outputs for RT-DETR experiments
utils/rt-detr/     # Code used to run experiments: README, requirements, notebooks and bash scripts
```

A small `benchmark/` package remains only as a backwards-compatible wrapper, so older commands such as
`python -m benchmark.benchmark` still work. New commands should use `python -m utils.rt-detr...` from the repository root.

## Public model set

| Short name | Checkpoint | Source |
|---|---|---|
| `rtdetr_hf_r18` | `PekingU/rtdetr_r18vd` | Hugging Face `transformers` |
| `rtdetr_hf_r50` | `PekingU/rtdetr_r50vd` | Hugging Face `transformers` |
| `rtdetr_hf_r101` | `PekingU/rtdetr_r101vd` | Hugging Face `transformers` |

The groups `p6`, `p6_hf`, and `hf` resolve to these three models.

## Install

Run these commands from the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install -r utils/rt-detr/requirements.txt
```

On Colab or a fresh machine, you can also run:

```bash
bash utils/rt-detr/setup_colab.sh
```

A root `requirements.txt` wrapper is also kept for compatibility, so `pip install -r requirements.txt` still works.

## Required COCO variables

For full protocol runs, set the COCO val2017 image directory and annotation file:

```bash
export COCO_IMAGES_DIR=/path/to/coco/val2017
export COCO_ANN=/path/to/coco/annotations/instances_val2017.json
```

The protocol uses COCO val2017, a fixed 2000-image subset with seed 42, batch size 1, 50 warmup iterations and 1000 timed iterations.

## Smoke test

This checks that imports, folder paths and output generation work without requiring COCO or a GPU:

```bash
python -m utils.rt-detr.benchmark \
  --dry-run \
  --models smoke \
  --bench-iters 1 \
  --warmup-iters 1 \
  --skip-profiler \
  --skip-map \
  --skip-viz \
  --no-zip \
  --output-dir ./output/rt-detr_smoke
```

## Run the PyTorch / Hugging Face baseline

```bash
python -m utils.rt-detr.benchmark \
  --models p6_hf \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --subset-size 2000 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 50 \
  --bench-iters 1000 \
  --map-max-images 2000
```

By default, results are written under:

```text
output/rt-detr/P6/
```

You can also use the convenience script:

```bash
bash utils/rt-detr/run_full_hf_on_t4.sh
```

The root wrapper `bash run_full_hf_on_t4.sh` is kept for compatibility.

## Run first PyTorch optimisations

### torch.compile FP32

```bash
python -m utils.rt-detr.benchmark \
  --models p6_hf \
  --precision fp32 \
  --torch-compile \
  --compile-mode reduce-overhead \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --owner P6_compile_fp32
```

### AMP FP16

```bash
python -m utils.rt-detr.benchmark \
  --models p6_hf \
  --precision amp_fp16 \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --owner P6_amp_fp16
```

## Run ONNX Runtime + TensorRT Execution Provider

```bash
PRECISION=fp16 bash utils/rt-detr/run_full_hf_on_t4_ort_trt.sh
```

Equivalent explicit command:

```bash
python -m utils.rt-detr.benchmark \
  --runtime ort_trt \
  --models p6_hf \
  --precision fp16 \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --output-dir ./output/rt-detr \
  --owner P6_ORT_TRT \
  --ort-onnx-dir ./output/rt-detr/onnx_models \
  --ort-cache-dir ./output/rt-detr/ort_trt_cache
```

## Run Nsight profiling wrappers

PyTorch / Hugging Face runtime:

```bash
PRECISION=fp32 TORCH_COMPILE=0 bash utils/rt-detr/run_nvidia_profilers.sh
PRECISION=fp32 TORCH_COMPILE=1 COMPILE_MODE=reduce-overhead bash utils/rt-detr/run_nvidia_profilers.sh
PRECISION=amp_fp16 TORCH_COMPILE=0 bash utils/rt-detr/run_nvidia_profilers.sh
```

ONNX Runtime + TensorRT runtime:

```bash
PRECISION=fp16 OWNER=P6_ORT_TRT_NSYS bash utils/rt-detr/run_nvidia_profilers_ort_trt.sh
```

Compatibility wrappers also remain under `optim/rt-detr/`.

## Validate outputs

```bash
python -m utils.rt-detr.validate_protocol \
  --outputs ./output/rt-detr \
  --owner P6 \
  --strict \
  --models rtdetr_hf_r18,rtdetr_hf_r50,rtdetr_hf_r101
```

## Output files

Each model folder contains the protocol files:

```text
config.yaml
results/latencies.csv
results/summary.csv
results/submodules.csv
results/backbone_ops.csv
results/kernels.csv
results/system_breakdown.csv
results/map.csv
traces/<model>_trace.json
charts/stacked_latency.png
charts/backbone_ops.png
```

Aggregated files are written under:

```text
output/rt-detr/<OWNER>/results/
```
