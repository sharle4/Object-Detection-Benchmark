# DSAI P6 Hugging Face-only benchmark/profiling suite

This version keeps only the Hugging Face RT-DETR models and removes all
MMDetection/MMCV/OpenMMLab dependencies.  It is designed to avoid the Colab
`mmcv` wheel/build problem while still producing the protocol files requested
for profiling and aggregation.

## Public model set

| Short name | Checkpoint | Source |
|---|---|---|
| `rtdetr_hf_r18` | `PekingU/rtdetr_r18vd` | Hugging Face `transformers` |
| `rtdetr_hf_r50` | `PekingU/rtdetr_r50vd` | Hugging Face `transformers` |
| `rtdetr_hf_r101` | `PekingU/rtdetr_r101vd` | Hugging Face `transformers` |

The groups `p6`, `p6_hf`, and `hf` all resolve to these three models.
There are no MMDetection models in the public registry.

## Protocol implemented

- COCO val2017 fixed subset, default 2000 images, seed 42.
- Batch size 1.
- 50 warmup iterations.
- 1000 CUDA Event timed iterations.
- torch.profiler traces kept per model.
- Per-model files: `config.yaml`, `latencies.csv`, `summary.csv`,
  `submodules.csv`, `backbone_ops.csv`, `kernels.csv`,
  `system_breakdown.csv`, `map.csv`, trace JSON, and charts.
- Aggregated files under `outputs/P6/results/`.

## Quick smoke test

```bash
python -m benchmark.benchmark \
  --models smoke \
  --dry-run \
  --subset-size 4 \
  --warmup-iters 1 \
  --bench-iters 2 \
  --profile-wait-steps 0 \
  --profile-warmup-steps 1 \
  --profile-active-steps 1 \
  --skip-map \
  --output-dir ./outputs_smoke \
  --zip-name smoke.zip
```

## Full Colab/T4 command

```bash
export COCO_IMAGES_DIR=/content/coco/val2017
export COCO_ANN=/content/coco/annotations/instances_val2017.json
bash run_full_hf_on_t4.sh
```

For detailed Colab cells using `git clone`, read
`COLAB_HF_ONLY_INSTRUCTIONS.md`.
