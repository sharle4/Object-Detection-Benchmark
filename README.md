# RT-DETR Profiling Suite

This version uses Hugging Face RT-DETR models and produces the summary files required
for profiling and aggregation.

## Public model set

| Short name | Checkpoint | Source |
|---|---|---|
| `rtdetr_hf_r18` | `PekingU/rtdetr_r18vd` | Hugging Face `transformers` |
| `rtdetr_hf_r50` | `PekingU/rtdetr_r50vd` | Hugging Face `transformers` |
| `rtdetr_hf_r101` | `PekingU/rtdetr_r101vd` | Hugging Face `transformers` |

The groups `p6`, `p6_hf`, and `hf` all resolve to these three models.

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

## How to Run

Download the rtdetr_colab notebook and import into google colab. Follow the instructions in the notebook to setup and profile the models in google colab using its T4 runtime.
