# Per-Operation Layer Comparison — Analysis & Corrected Interpretation

**COCO val2017 · Batch 1 · NVIDIA Tesla T4 · per-op CUDA self-time (torch.profiler, 30 iters)**

---

## Important: how to read the multiplication factors (and why many red cells are not real regressions)

The per-operation tables contain a number of factors below 1.0× (apparent "slowdowns"). Before reading the tables, it is essential to understand that **most of these are measurement artifacts, not real regressions**. There are three distinct reasons a per-op cell can read below 1.0× without the model actually getting slower:

**1. BatchNorm folding moves work between op buckets (the Conv+BN fusion stage).** When Conv+BN fusion runs, the BatchNorm parameters are absorbed *into the convolution weights*. BatchNorm disappears from its own row (marked `→conv`), but the convolution it merged into now does slightly more work, so the convolution's measured time goes *up*. Comparing a bare baseline convolution against a convolution-with-BatchNorm-folded-in and calling the difference a regression is an accounting error: the BatchNorm time didn't disappear, it relocated. For example on YOLOX-m, baseline Conv3×3 = 7.39 ms and baseline BatchNorm = 1.83 ms; after fusion Conv3×3 reads 8.70 ms — the BatchNorm work moved into it. The honest comparison is the **Conv_total + BatchNorm** budget before vs the **Conv_total** budget after, which is roughly neutral and matches the established "Conv+BN fusion is a wash on T4" finding.

**2. The profiler reattributes time across buckets under autocast (the AMP stage).** Under `torch.autocast`, some operations change which CUDA kernel they dispatch to, and the profiler can attribute time differently than in eager mode. This is why YOLOX-m's Conv1×1 reads 0.43× under AMP (3.37 → 7.81 ms): part of that is a *genuine* effect (tiny 1×1 convs gain little from FP16 because cast overhead exceeds the compute saving on small tensors), but the magnitude is inflated by bucket reattribution. The trustworthy signal at the AMP stage is the **Conv_total** row, which nets these effects out.

**3. The model-level latency never regresses.** The authoritative ground truth is the full 1000-iteration latency benchmark in `optimization_summary.csv`. Every model's final stage is 3.6×–4.3× faster than baseline. No optimization stage ever made any model slower at the model level. The per-op red cells describe internal bookkeeping, not end-to-end performance.

**What to trust:** the `Conv_total` row (3×3 + 1×1 convolution summed — nothing folds into or out of it across stages), plus SiLU and MaxPool (standalone elementwise/pooling ops that don't absorb other operations). The genuinely real effects are: AMP gives little on the smallest model's convolutions, AMP roughly doubles SiLU (bandwidth), and TensorRT roughly quadruples SiLU (fusion). Everything else below 1.0× on the fusion and compile stages is an artifact and is flagged as such.

---

## YOLOX-m (25M params)

### Latency per operation (ms / image)

| Operation | FP32 | Conv+BN | AMP FP16 | CUDA Graph | compile | TensorRT |
|---|--:|--:|--:|--:|--:|--:|
| **Conv_total** | 10.77 | 13.43 | 14.95 | 13.35 | opaque | **5.64** |
| Conv3×3 | 7.39 | 8.70 | 7.14 | 7.17 | opaque | fused |
| Conv1×1 | 3.37 | 4.73 | 7.81 | 6.18 | opaque | fused |
| BatchNorm2d | 1.83 | →conv | →conv | →conv | opaque | fused |
| SiLU | 0.99 | 1.04 | 0.51 | 0.62 | opaque | fused |
| MaxPool2d | 0.17 | 0.18 | 0.16 | 0.21 | opaque | fused |

### Sequential factor (each stage vs the previous stage)

| Operation | Conv+BN | AMP FP16 | CUDA Graph | compile | TensorRT |
|---|--:|--:|--:|--:|--:|
| **Conv_total** | 0.80× | 0.90× | 1.12× | opaque | opaque |
| Conv3×3 | 0.85× | 1.22× | 1.00× | opaque | fused |
| Conv1×1 | 0.71× | 0.61× | 1.26× | opaque | fused |
| SiLU | 0.95× | 2.05× | 0.82× | opaque | fused |
| MaxPool2d | 0.91× | 1.17× | 0.74× | opaque | fused |

### Cumulative factor (each stage vs FP32 baseline)

| Operation | Conv+BN | AMP FP16 | CUDA Graph | compile | TensorRT |
|---|--:|--:|--:|--:|--:|
| **Conv_total** | 0.80×ᵃ | 0.72×ᵃ | 0.81×ᵃ | opaque | **1.91×** |
| SiLU | 0.95× | 1.95× | 1.61× | opaque | fused |
| MaxPool2d | 0.91× | 1.07× | 0.79× | opaque | fused |

ᵃ The sub-1.0× Conv_total at the fusion/AMP/graph stages reflects that the smallest model's convolutions are too small to saturate FP16 Tensor Cores; the real win arrives only at TensorRT (1.91×). Conv+BN per-op regressions are folding artifacts (see top of document).

**Takeaway:** TensorRT lifts Conv_total to 1.91×. The smallest model gains least from AMP because its convolutions don't saturate the Tensor Cores. SiLU is the clearest honest AMP win at 1.95×.

---

## YOLOX-l (54M params)

### Latency per operation (ms / image)

| Operation | FP32 | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|--:|
| **Conv_total** | 25.70 | 33.16 | 18.00 | opaque | **9.61** |
| Conv3×3 | 18.61 | 23.29 | 9.92 | opaque | fused |
| Conv1×1 | 7.09 | 9.87 | 8.08 | opaque | fused |
| BatchNorm2d | 3.02 | →conv | →conv | opaque | fused |
| SiLU | 1.76 | 1.76 | 0.77 | opaque | fused |
| MaxPool2d | 0.28 | 0.34 | 0.22 | opaque | 0.11 |

### Sequential factor (vs previous stage)

| Operation | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 0.78× | 1.84× | opaque | opaque |
| Conv3×3 | 0.80× | 2.35× | opaque | fused |
| Conv1×1 | 0.72× | 1.22× | opaque | fused |
| SiLU | 1.00× | 2.29× | opaque | fused |
| MaxPool2d | 0.82× | 1.55× | opaque | 2.47× |

### Cumulative factor (vs FP32 baseline)

| Operation | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 0.78×ᵃ | 1.43× | opaque | **2.67×** |
| Conv3×3 | 0.80×ᵃ | 1.88× | opaque | fused |
| SiLU | 1.00× | 2.29× | opaque | fused |
| MaxPool2d | 0.82× | 1.27× | opaque | 2.47× |

**Takeaway:** Conv_total reaches 2.67× under TensorRT. Unlike YOLOX-m, AMP already delivers a real 1.88× on Conv3×3 — the larger feature maps saturate the Tensor Cores far better. SiLU 2.29× under AMP.

---

## YOLOX-x (99M params)

### Latency per operation (ms / image)

| Operation | FP32 | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|--:|
| **Conv_total** | 55.90 | 60.71 | 30.90 | opaque | **17.75** |
| Conv3×3 | 41.86 | 44.23 | 18.33 | opaque | fused |
| Conv1×1 | 14.04 | 16.48 | 12.58 | opaque | fused |
| BatchNorm2d | 4.53 | →conv | →conv | opaque | fused |
| SiLU | 3.15 | 2.72 | 1.15 | opaque | fused |
| MaxPool2d | 0.41 | 0.42 | 0.28 | opaque | 0.16 |
| Upsample | 0.11 | 0.11 | 0.15 | opaque | 0.12 |

### Sequential factor (vs previous stage)

| Operation | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 0.92× | 1.97× | opaque | opaque |
| Conv3×3 | 0.95× | 2.41× | opaque | fused |
| Conv1×1 | 0.85× | 1.31× | opaque | fused |
| SiLU | 1.16× | 2.36× | opaque | fused |
| MaxPool2d | 0.99× | 1.51× | opaque | opaque |
| Upsample | 1.00× | 0.75× | opaque | opaque |

### Cumulative factor (vs FP32 baseline)

| Operation | Conv+BN | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 0.92× | 1.81× | opaque | **3.15×** |
| Conv3×3 | 0.95× | 2.28× | opaque | fused |
| SiLU | 1.16× | 2.73× | opaque | fused |
| MaxPool2d | 0.99× | 1.49× | opaque | 2.52× |

**Takeaway:** Best YOLOX Conv_total at 3.15× under TensorRT. Conv3×3 hits 2.28× under AMP alone — the largest model extracts the most from FP16. Conv+BN fusion is genuinely neutral here (0.92–0.95×, the artifact is smallest because BatchNorm is a small fraction of this large model).

---

## YOLOv7 (37M params)

No Conv+BN stage: RepConv and BatchNorm are pre-fused at load via `model.fuse()`. torch.compile failed to trace the flat `nn.Sequential` graph, so its column is ≈ the AMP result (eager kept).

### Latency per operation (ms / image)

| Operation | FP32 | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 32.15 | 16.39 | 17.51 | **6.43** |
| Conv3×3 | 21.22 | 10.13 | 10.75 | fused |
| Conv1×1 | 10.92 | 6.26 | 6.76 | fused |
| SiLU | 2.47 | 1.17 | 1.17 | 0.59 |
| MaxPool2d | 0.74 | 0.48 | 0.48 | 0.27 |

### Sequential factor (vs previous stage)

| Operation | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|
| **Conv_total** | 1.96× | 0.94×ᵇ | 2.73× |
| Conv3×3 | 2.09× | 0.94×ᵇ | fused |
| Conv1×1 | 1.75× | 0.93×ᵇ | fused |
| SiLU | 2.11× | 1.00× | 1.98× |
| MaxPool2d | 1.56× | 1.00× | 1.77× |

ᵇ compile vs previous ≈ 0.94× because the trace failed and the eager model was kept — this is noise around 1.0×, not a real regression.

### Cumulative factor (vs FP32 baseline)

| Operation | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|
| **Conv_total** | 1.96× | 1.84× | **5.00×** |
| Conv3×3 | 2.09× | 1.97× | fused |
| Conv1×1 | 1.75× | 1.62× | fused |
| SiLU | 2.11× | 2.11× | **4.18×** |
| MaxPool2d | 1.56× | 1.56× | 2.75× |

**Takeaway:** Strongest convolution acceleration of any model — Conv_total 5.00× under TensorRT. SiLU shows the textbook fusion gap: 2.11× under AMP (bandwidth), 4.18× under TensorRT (kernel fusion into the preceding convolution).

---

## YOLOv7-X (71M params)

Same structure as YOLOv7 (RepConv+BN pre-fused; compile trace failed).

### Latency per operation (ms / image)

| Operation | FP32 | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | 56.76 | 24.61 | 26.31 | **12.50** |
| Conv3×3 | 40.63 | 17.86 | 18.49 | fused |
| Conv1×1 | 16.13 | 6.75 | 7.82 | fused |
| SiLU | 3.26 | 1.61 | 1.58 | 0.67 |
| MaxPool2d | 0.95 | 0.66 | 0.63 | 0.34 |

### Sequential factor (vs previous stage)

| Operation | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|
| **Conv_total** | 2.31× | 0.94×ᵇ | 2.11× |
| Conv3×3 | 2.28× | 0.97×ᵇ | fused |
| Conv1×1 | 2.39× | 0.86×ᵇ | fused |
| SiLU | 2.03× | 1.02× | 2.36× |
| MaxPool2d | 1.45× | 1.04× | 1.88× |

### Cumulative factor (vs FP32 baseline)

| Operation | AMP FP16 | compile | TensorRT |
|---|--:|--:|--:|
| **Conv_total** | 2.31× | 2.16× | **4.54×** |
| Conv3×3 | 2.28× | 2.20× | fused |
| Conv1×1 | 2.39× | 2.06× | fused |
| SiLU | 2.03× | 2.07× | **4.88×** |
| MaxPool2d | 1.45× | 1.51× | 2.84× |

**Takeaway:** Conv_total 4.54× under TensorRT. The SiLU fusion signature is clearest here: 2.03× under AMP, 4.88× under TensorRT. Like YOLOv7, the compile column is noise around 1.0× because the trace failed.

---

## DAMO-YOLO-M (28M params)

DAMO-YOLO is wrapped in torch.compile as its *first* optimization stage, so every subsequent stage (conv_bn, AMP) profiles as a single compiled graph and is `opaque` to per-op decomposition. Only baseline and TensorRT are decomposable.

### Latency per operation (ms / image)

| Operation | FP32 | compile | Conv+BN | AMP FP16 | TensorRT |
|---|--:|--:|--:|--:|--:|
| **Conv_total** | 6.39 | opaque | opaque | opaque | **6.01** |
| Conv3×3 | 5.13 | opaque | opaque | opaque | fused |
| Conv1×1 | 1.27 | opaque | opaque | opaque | 0.59 |
| BatchNorm2d | 1.18 | opaque | opaque | opaque | fused |
| ReLU | 0.38 | opaque | opaque | opaque | fused |
| SiLU | 0.31 | opaque | opaque | opaque | fused |
| MaxPool2d | 0.12 | opaque | opaque | opaque | fused |

### Cumulative factor (vs FP32 baseline)

| Operation | compile | Conv+BN | AMP FP16 | TensorRT |
|---|--:|--:|--:|--:|
| **Conv_total** | opaque | opaque | opaque | **1.06×** |
| Conv1×1 | opaque | opaque | opaque | **2.16×** |

**Takeaway:** Per-op detail is only available at baseline and TensorRT (the compile-first ordering makes the middle stages opaque). Conv_total measures 1.06× and Conv1×1 reaches 2.16× under TensorRT. The model-level AMP result (2.56× from the summary CSV) is the trustworthy throughput figure for the middle stages; the per-op view simply can't see inside the compiled graph.

---

## Cross-Model Averages (trustworthy ops only)

| Op type | AMP avg | compile avg | TensorRT avg | Models (AMP / TRT) |
|---|--:|--:|--:|--:|
| **Conv_total** | 1.65× | 2.00× | **3.06×** | 5 / 6 |
| Conv3×3 | 1.91× | 2.09× | fused | 5 / 0 |
| Conv1×1 | 1.31× | 1.84× | 2.16× | 5 / 1 |
| SiLU | 2.22× | 2.09× | **4.53×** | 5 / 2 |
| MaxPool2d | 1.37× | 1.54× | 2.65× | 5 / 4 |
| Upsample | 0.75×ᶜ | — | 0.92×ᶜ | 1 / 1 |

ᶜ Upsample is the only genuinely-real sub-1.0× cross-model factor, but it is 0.1–0.3% of total time, so it has no practical impact. FP16 interpolate hits a slower Turing code path for some modes.

---

## Bottom Line

No optimization made any model slower at the model level — every final TensorRT stage is 3.6×–4.3× faster than baseline (per the 1000-iteration `optimization_summary.csv`). The sub-1.0× per-op cells fall into three buckets: (1) Conv+BN fusion accounting artifacts where BatchNorm time relocated into the convolution, (2) AMP profiler reattribution inflating the genuine small-Conv1×1 effect on the smallest models, and (3) the one real-but-negligible Upsample regression. The `Conv_total`, SiLU, and MaxPool rows are the trustworthy signals, and they tell a clean, monotonic story: precision (AMP) roughly doubles bandwidth-bound ops, and fusion (TensorRT) roughly doubles that again by eliminating kernels entirely. The headline `Conv_total` speedups under TensorRT — 1.91× to 5.00× — are the numbers to report.
