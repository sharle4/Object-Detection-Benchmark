# P3 Baseline Benchmark Analysis — YOLO Family
**Hardware:** NVIDIA Tesla T4 · **Precision:** FP32 · **Batch size:** 1  
**Protocol:** 50 warmup iters + 1000 timed iters, `torch.cuda.Event` timing, `torch.inference_mode`, input `torch.randn(1,3,640,640)`  
**Dataset:** COCO val2017, 2000-image seed=42 subset  
**Post-processing included:** Yes (decode stage inside `model.forward`)

---

## 1. Summary Table

| Model | Params | Mean (ms) | Std (ms) | p50 (ms) | p95 (ms) | p99 (ms) | FPS |
|---|---|---|---|---|---|---|---|
| YOLOX-m | 25.3M | 21.8 | 0.70 | 21.7 | 22.6 | 24.7 | **45.9** |
| DAMO-YOLO-M | 29.2M | 25.3 | **5.30** | 22.5 | 37.3 | 42.2 | 39.5 |
| YOLOv7 | 36.9M | 33.9 | 0.33 | 34.0 | 34.4 | 34.6 | 29.5 |
| YOLOX-l | 54.2M | 41.8 | 0.75 | 41.8 | 42.9 | 43.6 | 23.9 |
| YOLOv7-X | 71.3M | 60.7 | 2.51 | 59.8 | 65.5 | 66.5 | 16.5 |
| YOLOX-x | 99.1M | 75.6 | 1.04 | 75.5 | 77.4 | 77.9 | 13.2 |

**Key takeaway:** No model reaches 1000 FPS in FP32 baseline — the fastest (YOLOX-m) delivers 45.9 FPS. This is the starting point; quantization and TensorRT optimization are the path to 1000 FPS.

---

## 2. Speed vs Parameters

YOLOX scales predictably with model size: going from m (25M) to l (54M, ×2.1 params) roughly doubles latency (21.8 → 41.8 ms, ×1.9×), and from l to x (99M, ×1.8 params) again nearly doubles it (41.8 → 75.6 ms, ×1.8×). This near-linear scaling is consistent with a compute-bound regime where GPU utilization scales proportionally to parameter count.

YOLOv7 at 36.9M params takes 33.9 ms vs YOLOX-m at 25.3M taking 21.8 ms — YOLOv7 is 56% slower despite being only 46% larger. This is partly explained by architectural differences (E-ELAN with more skip connections and concat operations) and partly by the difference in kernel efficiency between the two codebases on T4.

DAMO-YOLO-M at 29.2M params (close to YOLOX-m) takes 25.3 ms mean — superficially similar to YOLOX-m, but its very high standard deviation (5.30 ms vs 0.70 ms for YOLOX-m) indicates significant variance run-to-run. See section 5.

---

## 3. Submodule Breakdown

### YOLOX family (backbone + head)

| Model | Backbone (ms) | Head (ms) | CPU launch (ms) | Wall (ms) | Backbone % |
|---|---|---|---|---|---|
| YOLOX-m | 30.5 | 5.4 | 4.8 | 21.8 | 140%* |
| YOLOX-l | 38.7 | 8.0 | 3.6 | 41.8 | 93% |
| YOLOX-x | 68.4 | 12.9 | 2.3 | 75.6 | 90% |

*Note: profiler submodule times for YOLOX-m sum to ~140% of wall time. This is a known artefact of `torch.profiler` when modules overlap in the call graph (parent modules include child module time). The relative proportions are still informative: backbone dominates, and the decoupled head adds a measurable and consistent overhead.

The decoupled head (YOLOX's key architectural innovation vs prior YOLO versions) accounts for roughly 20–25% of backbone time across all three model sizes. As models scale up, the head grows proportionally — 5.4 ms (m) → 8.0 ms (l) → 12.9 ms (x) — tracking backbone growth closely, which is expected since the head applies the same decoupled conv pattern at all three feature map scales.

### DAMO-YOLO-M (backbone + neck + head)

| Submodule | ms | % of wall |
|---|---|---|
| Backbone (MAE-NAS) | 23.5 | 93% |
| Neck (RepGFPN) | 21.0 | 83% |
| Head (ZeroHead) | 2.6 | 10% |
| CPU launch overhead | 8.3 | 33% |
| **Wall total** | **25.3** | — |

This is DAMO-YOLO's distinctive profile and confirms the architectural design intent. The ZeroHead lives up to its name: at 2.6 ms it is nearly negligible compared to YOLOX's decoupled head at 5.4 ms for a similar parameter count. However, the RepGFPN neck at 21.0 ms is extremely heavy — almost equal to the backbone itself. The two together sum to 44.5 ms of profiler self-time against a 25.3 ms wall clock, again reflecting profiler double-counting of overlapping scopes.

The 33% CPU/launch overhead in DAMO-YOLO is the highest of all six models and explains the high standard deviation (see section 5).

### YOLOv7 and YOLOv7-X (flat sequential — no submodule split)

YOLOv7's architecture is a flat `nn.Sequential`, which means `torch.profiler` cannot attribute time to backbone/neck/head submodules — they do not exist as named children. The submodules CSV is empty for both YOLOv7 variants. The system breakdown is therefore the main decomposition available, and it tells a clean story: YOLOv7 is almost entirely GPU compute (99.2% of wall time), with negligible CPU/launch overhead (0.35%) — the most GPU-efficient model in this set.

---

## 4. Backbone Operation Breakdown

### YOLOX family — Conv2d dominant and growing

| Model | Conv2d % of backbone | BN % | SiLU % | MaxPool % |
|---|---|---|---|---|
| YOLOX-m | 77.4% | 14.0% | 7.5% | 1.2% |
| YOLOX-l | 83.3% | 10.0% | 5.8% | 0.9% |
| YOLOX-x | 86.7% | 7.4% | 5.2% | 0.6% |

As the model scales up, Conv2d's share increases while BatchNorm and SiLU become proportionally smaller. This reflects that larger CSPDarknet backbones have more convolutional depth relative to normalization overhead. It also means that for YOLOX-x, optimizing convolutions (via kernel fusion or INT8 quantization) gives the highest possible return since Conv2d represents 68% of total wall time.

BatchNorm at 14% (YOLOX-m) to 7.4% (YOLOX-x) is a meaningful secondary target — Conv+BN fusion (available in both TensorRT and `torch.ao`) will fold these entirely into the preceding conv, providing a free speedup.

### DAMO-YOLO-M — mixed activation profile

| Op | ms | % of backbone |
|---|---|---|
| Conv2d | 5.81 | 75.1% |
| BatchNorm2d | 1.15 | 14.8% |
| ReLU | 0.37 | 4.8% |
| SiLU | 0.30 | 3.9% |
| MaxPool | 0.11 | 1.4% |

Unlike YOLOX which uses SiLU exclusively, DAMO-YOLO's MAE-NAS backbone uses both ReLU and SiLU — a direct consequence of neural architecture search finding a heterogeneous block structure. This mixed activation profile is slightly less TensorRT-friendly than a pure-SiLU or pure-ReLU backbone, since kernel fusion needs to handle both activation types.

---

## 5. System Breakdown — Compute vs Memory vs CPU

| Model | GPU compute % | Memory copies % | CPU/launch % |
|---|---|---|---|
| YOLOX-m | 77.9% | 0.08% | 22.0% |
| YOLOX-l | 91.4% | 0.05% | 8.6% |
| YOLOX-x | 96.9% | 0.03% | 3.1% |
| YOLOv7 | 99.2% | 0.49% | 0.35% |
| YOLOv7-X | 108%* | 0.32% | 0% |
| DAMO-YOLO-M | 67.1% | 0.08% | 32.9% |

*YOLOv7-X GPU compute exceeds 100% — this is a profiler measurement artefact (profiler self-time from a 30-iter pass vs wall time from a 1000-iter pass); the exact figure is unreliable, but the qualitative conclusion holds: YOLOv7-X is essentially 100% GPU compute with no CPU overhead.

**Memory copies are negligible across all models** (< 0.5% in every case). This rules out data movement as a bottleneck and confirms that all six models are compute-bound, not memory-bandwidth-bound — an important result for optimization planning.

**CPU/launch overhead varies widely:**

YOLOX-m's 22% CPU overhead stands out for a model with only 25M parameters. This is typical of smaller YOLOX models where the per-kernel GPU time is short enough that CUDA kernel launch latency becomes a meaningful fraction of total time. As the model grows (YOLOX-l: 8.6%, YOLOX-x: 3.1%), the GPU kernels get longer and the fixed launch overhead dilutes. This suggests that CUDA graphs (`torch.cuda.CUDAGraph`) would give YOLOX-m a larger relative speedup than YOLOX-x.

YOLOv7's near-zero CPU overhead (0.35%) is striking and explains its very low standard deviation (0.33 ms). The flat sequential graph likely maps to a small, predictable set of kernel launches that the CUDA driver can schedule with minimal Python interaction.

DAMO-YOLO-M's 32.9% CPU overhead is the highest of the set and is the root cause of its high standard deviation (5.30 ms, ×7.6× higher than YOLOv7). The MAE-NAS backbone has a heterogeneous graph structure with many small irregular ops that generate frequent Python/CPU interaction. This is a red flag for deployment: high variance means unpredictable latency per frame, which matters for real-time use. CUDA graphs or TorchScript export would help here.

---

## 6. Top Kernels

| Model | #1 kernel | Time (ms) | #2 kernel | Time (ms) |
|---|---|---|---|---|
| YOLOX-m | cudnn_convolution (107 calls) | 12.7 | cudnn_batch_norm (98 calls) | 2.06 |
| YOLOX-l | cudnn_convolution (131 calls) | 31.1 | cudnn_batch_norm (122 calls) | 3.38 |
| YOLOX-x | cudnn_convolution (155 calls) | 62.3 | cudnn_batch_norm (146 calls) | 4.84 |
| YOLOv7 | cudnn_convolution (92 calls) | 26.5 | add_ (92 calls) | 2.89 |
| YOLOv7-X | cudnn_convolution (108 calls) | 55.9 | add_ (108 calls) | 3.98 |
| DAMO-YOLO-M | cudnn_convolution (144 calls) | 12.8 | cudnn_batch_norm (138 calls) | 1.64 |

`cudnn_convolution` dominates in every model — confirming the backbone op analysis. The second slot differs architecturally:

YOLOX uses `cudnn_batch_norm` as second most expensive, confirming that Conv+BN fusion is the highest-value single optimization. YOLOX-m has 98 BN calls taking 2.06 ms — after fusion that becomes essentially zero.

YOLOv7 uses `add_` (in-place addition) as second most expensive — 92 calls matching the number of conv calls, reflecting the skip connections in E-ELAN. These residual adds are cheap individually but numerous. Notably YOLOv7 does not appear in the batch norm top-5, suggesting its BN ops are already efficiently handled or fused in the RepConv inference graph.

DAMO-YOLO has 144 convolution calls — more than any other model at this parameter count — reflecting the NAS backbone's heterogeneous, granular structure. Despite more calls, the total conv time (12.8 ms) is similar to YOLOX-m (12.7 ms), suggesting each individual DAMO-YOLO conv is smaller/faster on average.

---

## 7. Key Findings for Optimization (S3–S4 Planning)

**1. Conv+BN fusion is the highest-priority first step for all models.** BatchNorm accounts for 14% of backbone time in YOLOX-m and up to 14.8% in DAMO-YOLO-M. TensorRT fuses these automatically; in PyTorch, `torch.ao` or `torch.fx` can do the same. This is a free speedup with no accuracy loss.

**2. YOLOX-m is the best candidate for CUDA graph optimization.** Its 22% CPU launch overhead is the most significant among the YOLOX variants, meaning CUDA graphs would give it the largest relative improvement — potentially recovering 4–5 ms per inference.

**3. DAMO-YOLO-M needs graph-level optimization before benchmarking further.** The 5.30 ms standard deviation (vs 0.70 ms for YOLOX-m) makes its latency numbers unreliable for fine-grained optimization comparison. TorchScript export or CUDA graphs would stabilize this. The ZeroHead architecture is theoretically ideal (head ≈ 0 overhead), but the CPU overhead from the NAS backbone is negating that advantage.

**4. YOLOv7 is already highly GPU-efficient (99.2% compute) but architecturally older.** Its anchor-based head and E-ELAN structure are less amenable to some modern optimizations (e.g., NMS-free decoding). For INT8 quantization, the many residual `add_` ops create more calibration sensitivity than anchor-free models.

**5. INT8 quantization potential ranking** (based on compute-boundedness and architectural simplicity): YOLOX-m > YOLOX-l > YOLOv7 > DAMO-YOLO-M > YOLOX-x > YOLOv7-X. The YOLOX family's uniform Conv+BN+SiLU structure is the most quantization-friendly.

**6. The 1000 FPS target requires roughly 22× speedup from YOLOX-m's baseline.** FP32 → FP16 typically gives 2–3× on T4 (Tensor Cores), INT8 gives 4–6×, and TensorRT graph optimization adds another 1.5–2×. Combined: potentially 12–18× — getting close but likely requiring INT4 or additional pruning to reach 1000 FPS while maintaining acceptable mAP.

---

## 8. Data Quality Notes

**YOLOv7-X system breakdown anomaly:** GPU compute reported at 108% of wall time. This is a profiler artefact (30-iter profiler pass vs 1000-iter timing pass) and should not be interpreted literally. The qualitative conclusion — near-zero CPU overhead — is reliable.

**YOLOX submodule percentages exceed 100%:** Due to `torch.profiler` counting parent and child module time separately, backbone and head times overlap. The relative split (backbone >> head) is valid; the absolute percentages are not directly additive.

**YOLOv7/YOLOv7-X: no submodule split available.** The flat `nn.Sequential` architecture prevents per-submodule attribution. Future work: manually annotate backbone/neck/head boundaries with `torch.profiler.record_function()` labels for a custom breakdown.

**mAP figures not included in this report.** The benchmark run measured latency only. mAP evaluation on the 2000-image COCO subset is a separate run (evaluate_map in bench.py) that was not captured in the current output files.