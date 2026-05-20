# Profiling analysis: RT-DETR and Grounding DINO object detection models

**Project:** DSAI object detection profiling / P6 models  
**Hardware in run:** NVIDIA Tesla T4, 14.6 GB  
**Software in run:** PyTorch 2.10.0 + CUDA 12.8  
**Benchmark input:** COCO val2017 image `000000397133`, shape `[3, 427, 640]`  
**Timing protocol:** batch size 1, 50 warmup iterations, 1000 timed CUDA-event iterations, plus a separate `torch.profiler` pass with 10 active steps for sub-module and kernel analysis.

---

## 1. Executive summary

The profiling run covered four Hugging Face models:

1. `RT-DETR (HF, R18)`
2. `RT-DETR (HF, R50)`
3. `RT-DETR (HF, R101)`
4. `Grounding DINO (HF, tiny)`

The central result is very clear: **RT-DETR R18 is the only real-time model in this run on a Tesla T4**, reaching **43.5 FPS** at batch size 1. RT-DETR R50 is much slower but still usable for moderate-latency inference at **18.3 FPS**. RT-DETR R101 falls to **11.3 FPS**, mainly because its larger CNN backbone dominates runtime. Grounding DINO tiny is in a completely different latency regime: **568.8 ms per image, or 1.8 FPS**, because most of its work is transformer / open-vocabulary computation rather than classical CNN feature extraction.

| Model | Mean latency (ms) | Std (ms) | P95 (ms) | P99 (ms) | FPS | Main bottleneck |
|---|---:|---:|---:|---:|---:|---|
| RT-DETR R18 | 23.009 | 1.833 | 26.894 | 30.048 | 43.5 | Encoder + decoder, with moderate backbone cost |
| RT-DETR R50 | 54.617 | 2.753 | 60.914 | 64.407 | 18.3 | Backbone + decoder |
| RT-DETR R101 | 88.882 | 2.831 | 94.888 | 98.153 | 11.3 | Backbone / convolution-heavy ResNet-101 |
| Grounding DINO tiny | 568.804 | 3.699 | 575.886 | 583.182 | 1.8 | Transformer encoder/decoder, linear layers, GEMM, synchronization overhead |

Speed comparisons:

- RT-DETR R18 is **2.37x faster** than RT-DETR R50.
- RT-DETR R18 is **3.86x faster** than RT-DETR R101.
- RT-DETR R18 is **24.7x faster** than Grounding DINO tiny.
- RT-DETR R50 is **1.63x faster** than RT-DETR R101.
- RT-DETR R101 is still **6.4x faster** than Grounding DINO tiny.

The most important design lesson is: **for real-time closed-set detection, keep the backbone and decoder small before adding open-vocabulary or heavy transformer components**. Grounding DINO is powerful because it can use text prompts, but this flexibility costs a very large amount of latency.

---

## 2. Scope and important caveats

The project plan includes P6 ownership of **DINO, Co-DETR, and RT-DETR R18/R50/R101**. However, this result bundle contains traces for **RT-DETR R18/R50/R101** and **Grounding DINO tiny** only. It does **not** contain measured results for MMDetection DINO R50 or Co-DETR R50. Grounding DINO should therefore be interpreted as an additional open-vocabulary DINO-style model, not as a direct replacement for closed-set DINO or Co-DETR.

The sub-module timings come from `torch.profiler`, not from the clean CUDA-event timing pass. They are useful for **relative bottleneck attribution**, but should not be treated as exact per-image latency. The profiler run collects traces and therefore adds overhead. In the tables below, the percentages are more meaningful than the raw profiler totals.

A second caveat is hook coverage. In the logs, `PostProcess` was skipped for the RT-DETR models, and both `Text-Encoder` and `PostProcess` were skipped for Grounding DINO because the expected hook targets were not found as standalone `nn.Module`s. Therefore, `Head = 0.0 ms` does **not** mean that prediction heads are free; it means the selected hook did not isolate that computation cleanly. Some head, text, or post-processing work may be folded into encoder/decoder/operator timings.

---

## 3. Model context

### 3.1 RT-DETR R18, R50, and R101

RT-DETR is a real-time DETR-style detector. It keeps the end-to-end transformer detection idea from DETR, but is engineered to be faster and more practical for real-time inference. In this run, the three RT-DETR variants differ mainly in backbone size:

- **R18** uses a smaller ResNet-18-style visual backbone. This keeps convolution cost low, so the transformer encoder and decoder become a large share of total time.
- **R50** uses a ResNet-50-style backbone. This increases convolution cost substantially, and the backbone becomes the largest bottleneck.
- **R101** uses a ResNet-101-style backbone. This deepens the convolutional feature extractor further, creating many more cuDNN convolution calls and pushing backbone cost above 50% of profiled model time.

Architecturally, RT-DETR sits between YOLO-style real-time detectors and classical DETR models: it avoids the proposal/RPN pipeline of Faster R-CNN and is designed around direct set prediction, but still contains a CNN backbone plus transformer encoder/decoder blocks.

### 3.2 Grounding DINO tiny

Grounding DINO is a text-conditioned, open-vocabulary detector. Instead of predicting only a fixed set of COCO classes from image features, it uses a text prompt and aligns image regions with language tokens. This makes it much more flexible than closed-set RT-DETR, but it introduces extra transformer and matrix-multiplication work.

The benchmark used a COCO-style prompt containing many class names. That means Grounding DINO is not just doing image detection; it is doing detection conditioned on a long text query. This helps explain why the backbone itself is only a tiny part of the profiled time, while encoder/decoder and linear algebra dominate.

---

## 4. Latency distribution insights

| Model | Mean (ms) | Min (ms) | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) | Coefficient of variation |
|---|---:|---:|---:|---:|---:|---:|---:|
| RT-DETR R18 | 23.009 | 20.771 | 22.363 | 26.894 | 30.048 | 37.915 | 7.97% |
| RT-DETR R50 | 54.617 | 50.542 | 53.652 | 60.914 | 64.407 | 69.688 | 5.04% |
| RT-DETR R101 | 88.882 | 81.861 | 88.611 | 94.888 | 98.153 | 99.888 | 3.19% |
| Grounding DINO tiny | 568.804 | 559.082 | 568.021 | 575.886 | 583.182 | 587.259 | 0.65% |

The RT-DETR models show higher relative jitter than Grounding DINO, especially R18. This does not mean R18 is unstable in absolute terms: its P99 is still only **30.0 ms**, which is near real-time video requirements. The reason the coefficient of variation looks high is that the mean is small; a few milliseconds of GPU scheduling, clock, or kernel-launch variation become a larger percentage of a 23 ms model.

Grounding DINO is slow but very stable. Its P99 is only about 14 ms above its mean, because the forward pass is so large that small launch-level variations are averaged out.

![Latency distribution](charts/latency_distribution.png)

---

## 5. Sub-module bottlenecks

The table below reports `torch.profiler` sub-module percentages. The raw totals are summed over the active profiler window, so the percentages are the main signal.

| Model | Backbone | Encoder | Decoder | Head | Interpretation |
|---|---:|---:|---:|---:|---|
| RT-DETR R18 | 27.5% | 38.9% | 33.6% | 0.0% | Small backbone; transformer blocks dominate. |
| RT-DETR R50 | 44.9% | 17.6% | 37.5% | 0.0% | Backbone becomes dominant, decoder remains expensive. |
| RT-DETR R101 | 50.6% | 21.7% | 27.7% | 0.0% | Deep backbone dominates; convolution scaling is the main cost. |
| Grounding DINO tiny | 1.0% | 64.8% | 34.2% | 0.0% | Open-vocabulary transformer computation dominates almost completely. |

![Stacked latency decomposition](charts/stacked_latency.png)

### 5.1 RT-DETR R18

RT-DETR R18 is the best-balanced and fastest model in the run. Its backbone accounts for only **27.5%** of profiled sub-module time, while the encoder and decoder together account for **72.5%**.

This means that for R18, simply replacing the backbone with an even smaller CNN would not produce a proportional speedup. The next bottleneck would immediately be transformer-side work: encoder feature interaction, decoder query processing, matrix multiplications, elementwise operations, and kernel-launch overhead.

### 5.2 RT-DETR R50

RT-DETR R50 shifts the bottleneck toward the CNN backbone. Backbone time rises to **44.9%**, and the top profiler events include `aten::cudnn_convolution` with **220.654 ms** over **970 calls** during the active profiler window.

The decoder remains large at **37.5%**, so R50 has two major bottlenecks: convolution-heavy feature extraction and transformer decoding. Optimizing only one side would leave a substantial amount of latency in the other.

### 5.3 RT-DETR R101

RT-DETR R101 is the clearest example of backbone scaling cost. The backbone reaches **50.6%** of profiled sub-module time, and `aten::cudnn_convolution` rises to **440.497 ms** over **1480 calls**.

This is exactly what we would expect from moving from ResNet-50 to ResNet-101: many more residual blocks means more convolution kernels, more feature-map reads/writes, and more intermediate activations. The accuracy gain from R101 would need to be very large to justify the latency increase.

### 5.4 Grounding DINO tiny

Grounding DINO tiny is dominated by transformer computation: **64.8% encoder** and **34.2% decoder**, with only **1.0% backbone**. This is the opposite of RT-DETR R50/R101.

The key reason is that Grounding DINO performs text-conditioned detection. It processes image features together with language-conditioned representations. This makes the model powerful for open-vocabulary detection, but it introduces many linear projections, GEMMs, LayerNorms, cross-attention-like operations, and synchronization points.

---

## 6. Backbone operation breakdown

The backbone operation profile confirms that the RT-DETR variants are convolution-dominated, while Grounding DINO is linear-layer dominated.

| Model | Conv2d | ReLU | LayerNorm | Linear | Main takeaway |
|---|---:|---:|---:|---:|---|
| RT-DETR R18 | 65.183 ms | 7.708 ms | 0.000 ms | 0.000 ms | CNN backbone dominated by convolutions. |
| RT-DETR R50 | 128.459 ms | 26.824 ms | 0.000 ms | 0.000 ms | Larger backbone increases convolution and activation work. |
| RT-DETR R101 | 239.601 ms | 37.628 ms | 0.000 ms | 0.000 ms | Deepest backbone has the highest convolution cost. |
| Grounding DINO tiny | 4.710 ms | 0.000 ms | 61.072 ms | 472.910 ms | Transformer/text-heavy pipeline dominated by linear layers. |

![Backbone operation breakdown](charts/backbone_ops.png)

For the RT-DETR models, Conv2d accounts for roughly **83-89%** of tracked backbone operation time. This suggests that any RT-DETR optimization effort should strongly consider:

- TensorRT or ONNX Runtime TensorRT execution for fused convolution kernels.
- FP16 or INT8 quantization for convolution-heavy paths.
- Conv-BN fusion where applicable.
- Smaller or more efficient backbones if mAP allows it.
- Static input shapes to help the runtime select stable kernels.

For Grounding DINO, the tracked operation time is mostly `Linear`, not Conv2d. This suggests a different optimization strategy:

- Optimize GEMM / `addmm` paths with FP16 or INT8.
- Fuse Linear + bias + activation where possible.
- Cache text embeddings for fixed class prompts.
- Reduce prompt length or class vocabulary when the task is closed-set.
- Consider distillation into a closed-set detector if real-time speed is required.

---

## 7. Kernel-level interpretation

### 7.1 RT-DETR kernel pattern

The RT-DETR models are dominated by cuDNN convolution kernels plus transformer GEMM and elementwise kernels.

| Model | Top relevant profiler event | Calls | Why it matters |
|---|---:|---:|---|
| RT-DETR R18 | `aten::cudnn_convolution` = 86.325 ms | 690 | Convolution remains the largest individual low-level operator family. |
| RT-DETR R50 | `aten::cudnn_convolution` = 220.654 ms | 970 | Backbone scaling creates many more convolution launches and more feature-map traffic. |
| RT-DETR R101 | `aten::cudnn_convolution` = 440.497 ms | 1480 | Deep backbone makes convolution the dominant cost. |

From the Chrome traces, the top concrete RT-DETR GPU kernels include cuDNN Winograd convolution kernels such as `_5x_cudnn_volta_scudnn_winograd_128x128...`, SGEMM kernels such as `volta_sgemm_128x64_*`, and many elementwise kernels. This is typical for CNN + transformer hybrid models:

- **Winograd cuDNN kernels** usually come from 3x3 convolution-heavy residual blocks.
- **SGEMM kernels** come from linear projections inside transformer encoder/decoder layers.
- **Elementwise kernels** come from additions, activations, normalization-related operations, bounding-box transformations, and tensor reshaping logic.

The number of CUDA kernels grows with model size:

| Model | Kernel launches in main trace | CUDA runtime/API time in trace | Kernel compute time in trace | Interpretation |
|---|---:|---:|---:|---|
| RT-DETR R18 | 6,660 | 56.916 ms | 180.979 ms | Many small kernels, but still manageable. |
| RT-DETR R50 | 11,400 | 132.285 ms | 457.886 ms | More convolution and transformer kernels. |
| RT-DETR R101 | 16,340 | 278.252 ms | 756.261 ms | Deep backbone amplifies both compute and launch/API overhead. |

The CUDA runtime/API time is not pure launch overhead; it includes synchronization and runtime calls visible in the trace. Still, the trend is meaningful: **larger RT-DETR variants do not only add arithmetic, they also add thousands of extra kernel launches and memory-touching operations**.

### 7.2 Grounding DINO kernel pattern

Grounding DINO tiny has a very different profile. The top profiler events include:

| Event / kernel family | Time / calls in active profiler window | Interpretation |
|---|---:|---|
| `aten::addmm` | 1809.400 ms over 3890 calls | Linear projections dominate; transformer-style GEMM is the core cost. |
| `volta_sgemm_128x128_tn` | 1092.638 ms over 480 calls | Large matrix multiplications. |
| `volta_sgemm_128x64_tn` | 837.032 ms over 3400 calls | Many smaller matrix multiplications. |
| `grid_sampler_2d_kernel` | 577.433 ms over 480 calls | Spatial sampling / deformable-style feature access is expensive. |
| `CatArrayBatchedCopy` | 575.021 ms over 160 calls | Tensor concatenation/copy overhead is non-trivial. |
| `aten::item` / `_local_scalar_dense` | ~3607 ms CPU time over 660 calls | CPU-GPU synchronization caused by scalar extraction. |
| `cudaStreamSynchronize` | ~3998 ms runtime/API time over 160 calls | Frequent synchronization stalls hurt end-to-end latency. |

The `aten::item` and `cudaStreamSynchronize` pattern is especially important. It suggests that part of the Hugging Face Grounding DINO execution path performs scalar reads or dynamic decisions that force synchronization between CPU and GPU. This is costly because it prevents the CPU from simply queuing GPU work asynchronously.

This does not mean Grounding DINO is a bad model. It means it is not naturally optimized for this strict closed-loop, batch-size-1, real-time benchmark. It is doing a richer open-vocabulary task and paying for it with more matrix multiplications, more tensor movement, and more synchronization.

---

## 8. What this teaches for building a better future object detector

### 8.1 Match the model family to the deployment task

For a fixed COCO-style closed-set detector, RT-DETR is far more appropriate than Grounding DINO in this hardware setting. Grounding DINO should be chosen when open-vocabulary flexibility matters more than raw FPS. If the final target is real-time closed-set inference, the best direction is not to optimize Grounding DINO directly; it is to use it as a teacher or labeling tool and distill into a faster closed-set detector.

### 8.2 Scaling the backbone has diminishing returns for latency

The RT-DETR scaling trend is steep:

- R18: 23.0 ms
- R50: 54.6 ms
- R101: 88.9 ms

Moving from R18 to R50 costs **+31.6 ms**, and moving from R50 to R101 costs another **+34.3 ms**. The likely accuracy gain must therefore be compared carefully against the latency cost. A better future model should use a backbone only as large as the mAP target requires.

Possible directions:

- Test smaller backbones before trying larger ones.
- Use compound scaling carefully: resolution, depth, width, and decoder size should be scaled together, not only backbone depth.
- Try efficient backbones such as MobileNet-style, ConvNeXt-Tiny-style, EfficientNet-style, or CSP/C2f-style blocks depending on framework support.
- Profile the backbone after every architecture change; do not assume a lower parameter count always gives lower latency.

### 8.3 Optimize the decoder, not only the backbone

For RT-DETR R18, the encoder and decoder are already over 70% of profiled sub-module time. This means that a future fast model should also reduce transformer-side cost:

- Reduce the number of decoder layers.
- Reduce the number of object queries.
- Reduce hidden dimension if accuracy allows it.
- Use deformable/sparse attention rather than dense attention when possible.
- Cache or precompute static positional embeddings.
- Prefer static shapes to enable compiler/runtime optimizations.

### 8.4 Kernel-launch overhead matters for small models

R18 is fast, but it still launches thousands of kernels in the trace. Once a model gets below roughly 20-30 ms, launch overhead and many small elementwise operations become increasingly visible. This suggests that future optimization should include:

- `torch.compile` experiments with static input shapes.
- TensorRT export for operator fusion and reduced launch count.
- CUDA Graphs for repeated same-shape inference.
- Fusing common patterns such as Linear + bias + activation, Conv + BN + activation, and normalization sequences.
- Reducing Python control flow in the inference path.

### 8.5 Avoid CPU-GPU synchronization in the forward path

The Grounding DINO trace shows many `aten::item` and `cudaStreamSynchronize` events. This is one of the strongest actionable findings. A future model or inference wrapper should avoid scalar extraction from GPU tensors during forward inference.

Concrete checks:

- Search for `.item()`, `.cpu()`, `.numpy()`, Python `if` statements depending on GPU tensor values, and Python loops over GPU tensor results.
- Move post-processing to vectorized GPU operations.
- Keep thresholds and top-k selection on GPU.
- Batch or fuse post-processing where possible.
- When using Hugging Face processors, separate preprocessing/post-processing from the timed region if the benchmark objective is pure model latency.

### 8.6 Use open-vocabulary models as teachers, not necessarily as deployed students

Grounding DINO can be valuable even if it is too slow for deployment. It can generate pseudo-labels, support data curation, or act as a teacher for knowledge distillation. A good future project direction would be:

1. Use Grounding DINO or DINO-style models to generate high-quality pseudo-labels or teacher logits.
2. Train a compact RT-DETR/YOLO-style student on the target classes.
3. Apply quantization-aware training or post-training INT8 quantization.
4. Export the student to TensorRT.
5. Compare mAP/latency trade-offs against RT-DETR R18 and R50 baselines.

### 8.7 Measure mAP alongside latency

The current profiling result is excellent for speed analysis, but a final model choice needs mAP. A model that is 2x faster but loses too much mAP may not be useful. The next result table should include:

- COCO mAP@[.50:.95]
- AP50 and AP75
- Small/medium/large object AP
- Mean latency, P95, P99
- FPS
- Model size / parameter count
- Peak memory

The best model is not the absolute fastest model; it is the best point on the mAP-latency-memory Pareto frontier.

---

## 9. Recommended next experiments

### Experiment 1: Establish an RT-DETR Pareto curve

Run COCO mAP and latency for RT-DETR R18/R50/R101 with the same input resolution and same benchmark protocol. This will show whether R50 or R101 gives enough accuracy improvement to justify the latency increase.

### Experiment 2: Optimize RT-DETR R18 first

RT-DETR R18 is already real-time, so it is the best candidate for deployment-oriented optimization. Try:

- FP16 inference.
- INT8 post-training quantization.
- TensorRT export.
- `torch.compile` with static input shapes.
- CUDA Graphs for repeated same-shape inference.

Track whether improvements come from lower kernel compute, fewer launches, or both.

### Experiment 3: Reduce Grounding DINO synchronization

Before trying to optimize Grounding DINO mathematically, inspect the path creating `aten::item` and `cudaStreamSynchronize`. If these come from avoidable post-processing or dynamic Python logic, removing them could give a large practical speedup.

### Experiment 4: Cache text computation for Grounding DINO

If the class prompt is fixed, tokenize and encode text once, then reuse it. If the Hugging Face model path does not make this easy, write a wrapper that separates text preprocessing/encoding from image inference.

### Experiment 5: Distill open-vocabulary knowledge into a compact detector

Use Grounding DINO as a teacher and train a compact closed-set detector. This is likely more promising for real-time detection than deploying Grounding DINO directly.

---

## 10. Final conclusion

The profiling results show two very different performance regimes.

**RT-DETR R18/R50/R101** are practical closed-set detectors whose latency scales mainly with backbone size and, secondarily, decoder/encoder complexity. RT-DETR R18 is the strongest deployment candidate because it reaches real-time speed on T4. R50 and R101 may be worth using only if their accuracy improvement is large enough.

**Grounding DINO tiny** is much slower because it solves a richer open-vocabulary, text-conditioned detection problem. Its profile is dominated by transformer encoder/decoder work, linear layers, SGEMM kernels, tensor movement, and CPU-GPU synchronization. It is better viewed as a flexible teacher or research baseline than as the direct real-time deployment model.

For a future better detector, the most promising path is: **start from RT-DETR R18 or a similarly efficient closed-set detector, reduce decoder/query cost, apply FP16/INT8/TensorRT, avoid CPU-GPU synchronization, and use Grounding DINO/DINO-style models for supervision or distillation rather than direct deployment.**
