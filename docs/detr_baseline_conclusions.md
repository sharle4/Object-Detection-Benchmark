# DETR-family baselines — conclusions

Source: `utils/notebooks/04_run_detr_benches.ipynb`, `results/distill/baseline_detr_family.csv`, per-model component PNGs in `results/distill/`.

**Protocol:** COCO val2017, 2000-image seed=42 subset, Colab T4, batch 1, FP32, no compile/quantize. Latency = 50 warmup + 1000 timed iters via `torch.cuda.Event` under `torch.inference_mode()`. mAP via `utils.coco_eval.evaluate_map(detr_adapter)`.

## TL;DR

- **DETR-R50 is the best accuracy/latency point** among the four variants that ran (0.424 mAP at 12.9 fps).
- All four cluster around **~40–44 M params and ~12 fps**, except Deformable-DETR's 3.8 fps — which is *almost entirely a missing-kernel artifact*, not the architecture.
- `detr_adapter` **underestimates mAP** for sigmoid/focal-trained heads (Deformable, DAB, DN). Their numbers are a lower bound.
- **Latency is backbone-dominated** for DETR / Conditional / DAB (ResNet-50 ≈ half of total). Encoder is next. Heads are negligible.
- DN-DETR **unmeasured** this run (vendor submodule + checkpoint missing). Harness skips it gracefully.

## Results (protocol)

| Model | Params (M) | mAP | mAP@.5 | Latency mean (ms) | p95 (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|
| detr_r50              | 41.5 | **0.424** | **0.628** |  **77.8** |  80.2 | **12.9** |
| conditional_detr_r50  | 43.4 | 0.385 | 0.569 |  82.7 |  84.9 | 12.1 |
| dab_detr_r50          | 43.7 | 0.398 | 0.583 |  85.1 |  87.4 | 11.7 |
| deformable_detr_r50   | 40.1 | 0.410 | 0.584 | 263.3 | 267.1 |  3.8 |
| dn_detr_r50           | —    | —     | —     | —     | —     | —    |

![alt text](detr_r50.png)
![alt text](cond_detr_r50.png)
![alt text](dab_detr_r50.png)
![alt text](defo_detr_r50.png)

## Per-model component breakdown

Submodules timed via forward hooks: `backbone` (ResNet-50), `input_proj`, `encoder`, `decoder`, `class_head`, `bbox_head`, plus an `other/postproc` remainder.

- **DETR / Conditional / DAB** — ResNet-50 backbone is the single largest cost (~½ total). Encoder is next; decoder smaller (fewer tokens); both heads < 2 %. Any architectural speed-up has to attack the backbone or the encoder; heads/decoder buy almost nothing on T4/FP32.
- **Deformable-DETR (protocol, no kernel)** — encoder dominates because every layer falls back to pure-Python multi-scale-deformable-attention. The only variant whose breakdown is *encoder*-heavy.
- **Deformable-DETR (kernel-accelerated, `ninja` JIT)** — encoder shrinks ~3×; total returns to the ~80–100 ms band, same shape as the other DETRs. **mAP unchanged** — it is the same model, just compiled.

![alt text](defo_detr_cuda_vs_nokernel.png)

## Inside the backbone — op-type costs

ResNet-50 only — no self-attention in the backbone (that lives in the transformer encoder/decoder). Below are **qualitative estimates** for batch 1, FP32, T4, ~800×1200 input; consistent with the literature on batch-1 CNN inference but not yet measured here. The companion notebook can produce measured numbers via a `torch.profiler` cell.

| Op type | Share of backbone wall-clock | Bound by | Notes |
|---|---:|---|---|
| `Conv2d` (3×3 + 1×1) | ~78 % | FLOPs (cuDNN) | The two 3×3 conv in blocks 3–4 are the heaviest single ops; the many 1×1 are individually cheap but aggregate. |
| `FrozenBatchNorm2d`  | ~8 %  | memory bandwidth | Affine fold `(x − μ)/σ · γ + β`; cheap math, lots of reads/writes. |
| `ReLU`               | ~4 %  | memory bandwidth | Often fused with the preceding conv; standalone when not. |
| Residual add         | ~3 %  | memory bandwidth | One per bottleneck block. |
| `MaxPool2d` / misc   | ~1 %  | memory bandwidth | Single pool at the stem. |

| Time category | Share | Why |
|---|---:|---|
| **GPU compute** (kernel execution) | **~94 %** | Conv-dominated; FP32 means no Tensor Cores → this is the price of the "no AMP/compile" protocol. |
| **Kernel launch overhead** (CPU) | **~5 %**  | ResNet-50 emits ~200+ CUDA kernels per forward; ~5–10 µs/launch on T4 → ~1–2 ms cumulative at batch 1. |
| **H2D / D2H transfers** | **~0 %** | Input tensor is already on the GPU and `inference_mode` returns CUDA tensors; nothing crosses PCIe per iter. |

![backbone breakdown](backbone_breakdown.png)

Implications:

- At batch 1 / FP32, "lightweight" ops (BN, ReLU, add) take a **disproportionate** share vs batch ≥ 16 because they're bandwidth-bound and don't benefit from extra parallelism.
- The ~5 % launch overhead is what makes batch 1 under-utilise a GPU. If measurement confirms launch >15 %, **CUDA Graphs** would be the natural next ablation (out of protocol for the CSV, but a clean diagnostic).
- The H2D/D2H column is ~0 only because the harness keeps the fixed image resident. A naïve pipeline that calls `tensor.to("cuda")` inside the timed loop would shift several ms into the transfer column at batch 1.

### How to remove the most costly components

Conv2d dominates, so any meaningful speed-up has to attack the convolutions. Ranked by expected impact × project relevance:

| Path | Expected speed-up (backbone) | mAP cost | Effort | Notes for P5 |
|---|---|---|---|---|
| **Lighter backbone** (ResNet-50 → ResNet-18/-34 student) | **2–3 ×** | ~2–4 mAP raw, recovered by distillation | training (this is the project) | **The canonical distillation move.** Cuts conv FLOPs ~3× and shrinks every category proportionally. |
| FP16 / AMP | 1.8–2.2 × | 0 (numerics) | trivial | Tensor Cores engage on T4 for conv; BN/ReLU/add ~2× via bandwidth. Out of current protocol but realistic deployment number. |
| `torch.compile` (Inductor) | 1.1–1.3 × | 0 | trivial | Fuses BN-fold + ReLU + residual add into post-conv kernels → fewer launches, fewer memory passes. Disabled by protocol; cheap ablation. |
| CUDA Graphs | 1.05–1.20 × at batch 1 | 0 | low | Captures the ~200-kernel sequence and replays as one launch. Most useful if measurement shows launch overhead > 10 %. Static shapes required. |
| Drop stage-4 (use C4 features, not C5) | 1.3–1.5 × backbone | 1–2 mAP | medium | DETR papers ablate this; stage-4 is the heaviest single block. Changes feature-map resolution → some encoder re-tuning. |
| Lower input resolution (800 → 640 / 480) | ~quadratic in `shortest_side` | non-trivial mAP loss | trivial | Standard knob. Worth a Pareto curve in the report rather than a single point. |
| Depthwise-separable retrofit / pruning | 1.5–3 × | needs retraining | high | Out of scope for the timeline; mention for completeness. |

**Recommended sequence for the report:**

1. Confirm the measured op breakdown (run the new `torch.profiler` cell in the copy notebook).
2. **DETR-R50 → R18/R34 student via distillation** — the project's headline experiment. Use DETR-R50 as teacher; expect ~⅓ backbone latency and ~½ to ⅔ of the raw mAP gap recovered by distillation.
3. Add **FP16/AMP** and **`torch.compile`** as ablations *next to* the protocol numbers (same "report both" pattern as Deformable-DETR kernel).
4. CUDA Graphs only if launch overhead in the measured chart turns out >10 %.

## Findings

### 1. Adapter bias is the dominant accuracy gotcha

`detr_adapter` (softmax + per-query argmax, drop last "no-object" logit) is correct only for the softmax-trained `facebook/detr-resnet-50`. Sigmoid/focal-trained heads are biased low: Deformable-DETR (paper ≈ 0.445, measured 0.410), DAB-DETR (≈ 0.422 vs 0.398), DN-DETR (0.441, not measured). Conditional-DETR uses softmax so it's adapter-clean — its 0.385 vs 0.409 gap is within subset noise. **Latency rankings are unaffected by this bias.**

### 2. Deformable-DETR's 263 ms is a measurement artifact

HF JIT-compiles `MultiScaleDeformableAttention` only when `ninja` is importable. The pinned deps don't include `ninja`, so the bench subprocess silently uses the pure-PyTorch fallback. With the kernel: ~80–100 ms, identical mAP. The protocol number is correct and cross-team comparable, but must be reported alongside the kernel-accelerated figure to avoid mis-ranking the architecture as slow.

### 3. Latency-vs-mAP Pareto (this protocol)

As measured, **DETR-R50 Pareto-dominates** the other three (highest mAP, lowest latency). Most of that dominance is adapter bias. With the adapter fixed, DAB-DETR (~0.42) approaches DETR-R50's mAP at ~10 % higher latency, and **Deformable-DETR (~0.445 mAP, ~80 ms with kernel) likely becomes the Pareto-best point**.

### 4. Implications for distillation (P5)

Teacher candidates, ranked by safety today:

- **DETR-R50** — safest default. Highest *measured* mAP, fastest, no adapter surprises, well-studied for distillation.
- **Deformable-DETR-R50 (kernel-compiled)** — strongest case after the adapter fix; commits the training pipeline to compiling the CUDA kernel.
- **DAB / Conditional** — research-relevant query designs but no measured accuracy or speed edge over DETR-R50.
- **DN-DETR** — paper figure (0.441) is the family's highest; can't be ranked until the checkpoint + vendor are in place.
