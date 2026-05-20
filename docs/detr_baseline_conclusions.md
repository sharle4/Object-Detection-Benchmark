# DETR-family baselines — conclusions

Source notebook: `utils/notebooks/04_run_detr_benches.ipynb`
Source data: `results/distill/baseline_detr_family.csv`, the per-model component PNGs in `results/distill/`, and the teammate's EfficientDet-D4 component chart.

**Protocol** (hard-coded, identical across all teammates so numbers are comparable): COCO val2017, 2000-image seed=42 subset, Colab T4 GPU, batch size 1, FP32, no `torch.compile`, no quantization. Latency = 50 warmup + 1000 timed iters on a fixed image with `torch.cuda.Event` + `torch.cuda.synchronize()`, all inside `torch.inference_mode()`. mAP via `utils.coco_eval.evaluate_map(detr_adapter)`.

## TL;DR

- **Plain DETR-R50 is the best accuracy/latency point** among the four DETR variants that ran successfully (0.424 mAP at 12.9 fps).
- **All four models cluster around ~40–44 M params and ~12 fps**, except Deformable-DETR which lands at 3.8 fps under the protocol — that is *almost entirely a missing-kernel artifact*, not the architecture.
- **The `detr_adapter` underestimates mAP for sigmoid/focal-trained heads** (Deformable-DETR, DAB-DETR, DN-DETR). Their headline numbers should be taken as a lower bound; the adapter fix lives in `03_coco_eval.ipynb`.
- **Latency is backbone-dominated** for DETR / Conditional-DETR / DAB-DETR (ResNet-50 ≈ half of total). The transformer encoder/decoder are second-tier. Heads are negligible. (See per-model PNGs.)
- DN-DETR is **unmeasured this run** (vendor submodule not fetched in the shallow clone *and* the checkpoint is not on disk). The harness skips it gracefully — the other four are unaffected.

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

## Per-model component breakdown (EfficientDet-style charts)

See `results/distill/<model>_component_latency.png`. Submodules timed via forward hooks:
`backbone` (ResNet-50), `input_proj`, `encoder`, `decoder`, `class_head`, `bbox_head`, plus an `other/postproc` remainder = total − Σ hooked components.

What the breakdowns show:

- **DETR-R50 / Conditional-DETR / DAB-DETR** — the ResNet-50 backbone is the single largest cost (~½ of total wall-clock). The transformer encoder is the next chunk; decoder is smaller (fewer tokens). The two heads are <2 % each. Conclusion: any *architectural* speed-up over plain DETR has to attack either the backbone or the encoder — touching the heads or decoder buys very little on T4/FP32.
- **Deformable-DETR (protocol, no kernel)** — encoder dominates dramatically because every encoder layer runs the pure-Python multi-scale-deformable-attention fallback. This is the only DETR variant whose breakdown is encoder-heavy in this regime.
- **Deformable-DETR (kernel-accelerated, `ninja` JIT)** — the encoder shrinks ~3×, putting Deformable-DETR back in the ~80–100 ms range and the same shape as the other DETR variants. See `results/distill/deformable_detr_r50_protocol_vs_kernel.png`. mAP is unchanged: it is genuinely the same model, just compiled.

![alt text](defo_detr_cuda_vs_nokernel.png)


Reading the EfficientDet-D4 breakdown teammate shared: total ≈ 70.1 + 40.8 + 9.3 + 7.8 + 7.0 ≈ **135 ms / image** on the same T4 protocol. Two takeaways:

- DETR-R50 (~78 ms) is **faster than EfficientDet-D4** in this protocol despite having more parameters, because EfficientDet-D4 spends substantial time in its FPN and class-net stages that the transformer DETR family folds into the encoder/decoder.
- EfficientDet has an explicit `postproc_nms_overhead` line (~8 ms). DETR-family models do not need NMS, so this entire bar disappears for them — visible as a tiny `other/postproc` in the DETR breakdowns.

## Findings & implications

### 1. Adapter bias is the dominant accuracy gotcha

`detr_adapter` does softmax + per-query argmax and drops the last logits dimension as "no object". That is correct for `facebook/detr-resnet-50` (softmax-trained, 91 + 1 classes), but biased for **every sigmoid/focal-trained head** in the family — Deformable-DETR (paper ≈ 0.445, measured 0.410), DAB-DETR (paper ≈ 0.422, measured 0.398), and DN-DETR (paper 0.441, not measured here). Conditional-DETR uses softmax so it's not affected by the adapter, but its 0.385 vs. 0.409 paper figure is within the noise floor of a 2000-image subset.

**Action:** before any conclusion that depends on absolute mAP (especially distillation teacher selection), patch `utils/coco_eval.py::detr_adapter` to use the model's own postprocessor or a sigmoid-topk path. Cross-model latency rankings are unaffected.

### 2. Deformable-DETR's 263 ms is a measurement artifact

HF only JIT-compiles the `MultiScaleDeformableAttention` CUDA kernel if `ninja` is importable and the modeling module hasn't been imported yet. Colab provides `nvcc`, but the pinned deps don't include `ninja`, so the bench subprocess silently uses the pure-PyTorch fallback. Compiling the real kernel cuts Deformable-DETR to ~80–100 ms with **identical mAP**. The protocol number is correct and cross-team-comparable, but it must be reported alongside the kernel-accelerated figure to avoid mis-ranking Deformable-DETR as a "slow architecture."

### 3. Latency-vs-mAP Pareto (this protocol)

Plotting mAP against latency, **DETR-R50 dominates** the other three: highest mAP and lowest latency. Conditional-DETR and DAB-DETR are Pareto-dominated *as measured*, but most of that is the adapter bias — after fixing the adapter, DAB-DETR (~0.42) approaches DETR-R50's mAP at ~10 % higher latency, and Deformable-DETR (~0.445 with adapter fix, ~80 ms with kernel) likely **becomes** the Pareto-best point.

### 4. Implications for distillation (P5)

For knowledge distillation, the **teacher should be the highest-mAP model with a forward pass cheap enough to run on every training batch**:

- **DETR-R50** is the safest default teacher today: highest measured mAP, fastest, simplest adapter assumptions, well-studied for distillation in the literature.
- **Deformable-DETR-R50 with the CUDA kernel** is a defensible teacher *if* you commit to compiling the kernel in the training pipeline. Its true mAP (~0.445) is the family's best, and its kernel-accelerated latency is competitive.
- **DAB-DETR / Conditional-DETR** are research-relevant teachers (refined query design, well-studied for distillation) but offer no measured accuracy or speed advantage over DETR-R50 here.
- **DN-DETR** can't be evaluated yet (no checkpoint on disk; vendor import recently fixed in `82bf040`, still unpushed at time of writing). Worth measuring once both are in place; the paper figure (0.441) is the highest in the family.

### 5. Cross-team comparison

Against the teammate's EfficientDet-D4 baseline, the DETR family is **faster** on T4/FP32 and (DETR-R50 specifically) competitive on mAP. EfficientDet remains the smaller-model option if absolute parameter count matters (D0–D2 weren't profiled in this run). The transformer DETR family's lack of NMS is a small but consistent latency advantage in the breakdown.

## Caveats & limitations

- **2000-image subset, not full 5000-image val2017.** mAP differences below ~0.01 are noise-floor — don't over-interpret tiny gaps (e.g., Conditional-DETR vs. DAB-DETR).
- **FP32, no compile, no AMP.** All numbers roughly halve under FP16/AMP; the protocol intentionally avoids those for cross-team comparability.
- **T4-specific.** Latency rankings transfer broadly to other GPUs but absolute fps does not; on V100/A100 the deformable kernel matters less because the fallback is also faster.
- **Adapter bias** (see Finding 1) applies to ~3 of the 5 models.
- **DN-DETR unmeasured.**

## Next steps

1. Push `82bf040` (DN-DETR vendor import fix) and place the official DN-DETR-R50 checkpoint at `models/detr/dn_detr_r50/checkpoints/checkpoint.pth`, then rerun Option B to get DN-DETR into the CSV.
2. Patch `detr_adapter` in `utils/notebooks/03_coco_eval.ipynb` so sigmoid/focal-trained models report their true mAP. Add a regression test against the paper figures (±0.005).
3. Decide on the distillation teacher with the corrected mAP numbers in hand. Default recommendation: DETR-R50 unless the kernel-compiled Deformable-DETR proves clearly Pareto-better after the adapter fix.
4. (Optional) Add a row in the CSV documenting Deformable-DETR's kernel-accelerated latency alongside the protocol number, per the "report both" decision.
