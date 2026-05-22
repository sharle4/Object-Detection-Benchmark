# RT-DETR / Grounding DINO HF baselines — conclusions

**Protocol:** NVIDIA Tesla T4, 14.6 GB; PyTorch 2.10.0 + CUDA 12.8; batch size 1; benchmark input COCO val2017 image `000000397133`, shape `[3, 427, 640]`. Latency = 50 warmup iterations + 1000 timed CUDA-event iterations. Component/kernel analysis comes from a separate `torch.profiler` pass with 10 active steps.

## TL;DR

- **RT-DETR (HF, R18) is the best latency point** in this run: **23.0 ms mean / 43.5 fps**, with p95 **26.9 ms**.
- RT-DETR latency scales strongly with backbone depth: **R50 is 2.4x slower than R18**, and **R101 is 1.6x slower than R50**.
- **Grounding DINO (HF, tiny) is much slower on this single-image T4 protocol**: **568.8 ms / 1.8 fps**, or **10.4x slower than RT-DETR R50**.
- RT-DETR R18/R50/R101 are relatively stable across 1000 timed iterations; their p95 values are close to mean. Grounding DINO is also stable in absolute spread, but at a much higher latency floor.

## Results (protocol)

| Model | Latency mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | p99 (ms) | FPS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RT-DETR (HF, R18) | 23.0 | 1.8 | 22.4 | 26.9 | 30.0 | 43.5 |
| RT-DETR (HF, R50) | 54.6 | 2.8 | 53.7 | 60.9 | 64.4 | 18.3 |
| RT-DETR (HF, R101) | 88.9 | 2.8 | 88.6 | 94.9 | 98.2 | 11.3 |
| Grounding DINO (HF, tiny) | 568.8 | 3.7 | 568.0 | 575.9 | 583.2 | 1.8 |

![comparison table](charts/comparison_table.png)

![latency distribution](charts/latency_distribution.png)

## Per-model component breakdown

Profiler submodules are GPU annotation totals from the 10 active profiler steps, normalized to ms/step. These are useful directionally, but they are not a perfect exclusive partition of CUDA-event wall latency: annotations can overlap or omit unannotated work, especially for Grounding DINO.

| Model | Backbone (ms/step) | Encoder (ms/step) | Decoder (ms/step) | Head (ms/step) | Annotated total (ms/step) | Mean latency (ms) | Unannotated/overlap (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RT-DETR (HF, R18) | 9.5 | 13.5 | 11.6 | 0.0 | 34.7 | 23.0 | -11.7 |
| RT-DETR (HF, R50) | 27.4 | 10.7 | 22.8 | 0.0 | 60.9 | 54.6 | -6.3 |
| RT-DETR (HF, R101) | 52.6 | 22.5 | 28.8 | 0.0 | 103.8 | 88.9 | -14.9 |
| Grounding DINO (HF, tiny) | 1.3 | 85.6 | 45.2 | 0.0 | 132.1 | 568.8 | 436.7 |

![stacked latency](charts/stacked_latency.png)

- **RT-DETR R18** — fastest overall. The encoder and decoder are comparable to the backbone at this small scale; reducing the backbone alone will not buy as much as it does for deeper RT-DETR variants.
- **RT-DETR R50** — the best middle point among RT-DETR variants measured here. Backbone and decoder are the largest annotated regions, while encoder is smaller.
- **RT-DETR R101** — latency is dominated by the deeper backbone. The R101 backbone annotation is about **1.9x** the R50 backbone annotation.
- **Grounding DINO tiny** — annotated encoder/decoder blocks do not explain the full CUDA-event latency. Kernel-level profiling shows the missing cost is largely GEMM/linear work plus heavy copy/concat and grid-sampling kernels.

## Kernel-level findings

| Model | Top GPU kernel categories (ms/step, share) |
| --- | --- |
| RT-DETR (HF, R18) | convolution 7.8 (43%); GEMM / linear 4.3 (24%); elementwise 4.1 (23%); copy/concat 0.7 (4%); other kernel 0.4 (2%) |
| RT-DETR (HF, R50) | GEMM / linear 15.5 (34%); elementwise 13.7 (30%); convolution 13.2 (29%); copy/concat 1.1 (2%); grid sampling 0.8 (2%) |
| RT-DETR (HF, R101) | convolution 26.3 (35%); GEMM / linear 25.7 (34%); elementwise 19.9 (26%); copy/concat 1.2 (2%); grid sampling 1.0 (1%) |
| Grounding DINO (HF, tiny) | GEMM / linear 251.8 (45%); elementwise 91.2 (16%); copy/concat 90.6 (16%); grid sampling 57.7 (10%); reduction 30.7 (6%) |

![backbone ops](charts/backbone_ops.png)

### 1. RT-DETR latency is backbone-depth sensitive

R18, R50, and R101 follow the expected scaling pattern: deeper RT-DETR backbones cost substantially more latency on T4. R18 reaches **43.5 fps**, R50 reaches **18.3 fps**, and R101 reaches **11.3 fps** under the same CUDA-event protocol. For single-image inference on this hardware, R18 is the safest low-latency default.

### 2. Grounding DINO tiny is the outlier

Grounding DINO tiny is not merely slower by a small constant factor. Its mean latency is **568.8 ms**, compared with **54.6 ms** for RT-DETR R50 and **23.0 ms** for RT-DETR R18. The profiler points to transformer-heavy GEMM/linear work, copy/concat overhead, and grid sampling as the major CUDA costs.

### 3. p95 does not change the ranking

The p95 ranking is the same as the mean-latency ranking: R18, R50, R101, then Grounding DINO tiny. There are no large p95 spikes that would change the deployment conclusion for batch-1 inference.

### 4. Accuracy/Pareto interpretation is intentionally limited

The provided artifacts do not include mAP, mAP@.5, or parameter counts. That means this run supports a **latency and profiler conclusion only**. Any teacher/student or deployment decision that depends on accuracy should be paired with a separate COCO evaluation pass before claiming an accuracy/latency Pareto winner.

## Practical implications

- **Lowest-latency deployment candidate:** RT-DETR (HF, R18).
- **Balanced RT-DETR candidate:** RT-DETR (HF, R50), if R18 accuracy is insufficient in a separate evaluation.
- **Highest-cost RT-DETR candidate:** RT-DETR (HF, R101); use only if its accuracy gain justifies the **88.9 ms** mean latency.
- **Grounding DINO tiny:** not competitive for pure batch-1 latency on this T4 protocol, but may still be relevant when open-vocabulary grounding is required.
