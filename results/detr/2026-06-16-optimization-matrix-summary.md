# DETR acceleration — matrix results summary (2026-06-16)

**Hardware:** Tesla T4 (15 GB), confirmed via `nvidia-smi` (driver 580.82.07, CUDA 13.0).
**Protocol:** batch 1, fixed 640×640 image, 50 warmup + 1000 iters, `torch.cuda.Event`,
**p50** latency. Baseline measured **in-session** back-to-back on the identical image (so the
speedups are clean deltas, not cross-session comparisons). Latency only — mAP validated
separately (see below).

## Results (p50 ms, speedup vs in-session baseline)

| config | detr | conditional | dab | deformable |
|---|---|---|---|---|
| baseline | 36.7 | 42.7 | 44.7 | 130.5 |
| +convbn | 35.9 (1.02×) | 38.9 (1.10×) | 41.4 (1.08×) | 127.3 (1.03×) |
| +amp | 34.4 (1.07×) | 39.7 (1.08×) | **49.8 (0.90×)** | 101.0 (1.29×) |
| +convbn+amp | 27.7 (1.33×) | 32.3 (1.32×) | 42.8 (1.05×) | 91.1 (1.43×) |
| +amp-backbone | 30.0 (1.22×) | 33.9 (1.26×) | 41.7 (1.07×) | 104.7 (1.25×) |
| +convbn+amp-backbone | 22.9 (1.61×) | 25.8 (1.65×) | 34.3 (1.30×) | 95.7 (1.36×) |
| +cudnnbench | 38.6 (0.95×) | 42.7 (1.00×) | 45.1 (0.99×) | 130.8 (1.00×) |
| +convbn+cudnnbench | 35.1 (1.05×) | 39.1 (1.09×) | 41.3 (1.08×) | 127.3 (1.03×) |
| +chlast+amp-backbone | 29.7 (1.24×) | 32.5 (1.32×) | 39.8 (1.12×) | 103.4 (1.26×) |
| +convbn+chlast+amp-backbone | 22.5 (1.64×) | 24.8 (1.72×) | 33.4 (1.34×) | 93.8 (1.39×) |
| +compile | 31.3 (1.17×) | 34.6 (1.23×) | 37.0 (1.21×) | 102.4 (1.27×) |
| **+compile+amp** | **11.3 (3.24×)** | **12.5 (3.41×)** | **14.0 (3.20×)** | **60.5 (2.16×)** |
| +compile+amp-backbone | 14.9 (2.46×) | 17.7 (2.41×) | 20.2 (2.21×) | 63.5 (2.05×) |
| +superfast | 20.7 (1.77×) | 24.3 (1.76×) | 26.7 (1.67×) | 93.8 (1.39×) |

## Analysis

**`+compile+amp` is the clear winner on every model** (3.2–3.4× on the small models, 2.16× on
Deformable). At batch 1 the DETR family is kernel-launch-bound; `torch.compile`'s
`reduce-overhead` mode captures a whole-model CUDA graph that collapses that launch overhead,
and FP16 autocast lights up the otherwise-idle Tensor Cores. The two compound.

**CUDA graphs flip the AMP story (the key new finding).** In Part 1 the per-op data said
"scope AMP to the backbone — full `+amp` regresses the bs=1 head-Linear." That holds **in
eager**: the eager winner is `+convbn+chlast+amp-backbone` (1.34–1.72×) and blunt `+amp`
actually *regresses* dab (0.90×). But once compiled, **full FP16 beats scoped FP16**:
`+compile+amp` (3.2–3.4×) clearly beats `+compile+amp-backbone` (2.2–2.5×). The head-Linear
FP16 penalty was a *kernel-launch-overhead artifact* — cudagraph capture removes the launch
overhead, so the tiny FP16 head matmuls stop hurting and full FP16 wins.

**The hand-stacked `+superfast` is dominated and not worth its complexity.** It lands at
1.67–1.77× — better than the best *eager* config, but far behind `+compile+amp` (e.g. detr
20.7 ms vs 11.3 ms). Reason: superfast deliberately compiles the head with `mode="default"`
(no cudagraphs, to avoid the two-submodule cudagraph crash), so it sacrifices exactly the
whole-model cudagraph win that makes `+compile+amp` great. Its acceptance criterion ("beat
every single lever") fails. **Recommendation: drop superfast in favour of `+compile+amp`.**

**Secondary confirmations.** `cudnn.benchmark` is a no-op (0.95–1.00×). `+convbn` alone saves
~1–4 ms. `channels_last` adds a small, real gain over `+amp-backbone`.

**Deformable.** `+compile+amp` (60.5 ms, 2.16×) is best; `+compile` ran cleanly (graph breaks
tolerated). The 130.5 ms baseline is well below the 263 ms pure-PyTorch MSDA fallback, which
suggests the MSDA CUDA kernel (technique #3) was active this session (ninja present) — worth
confirming with `verify_msda`, since it shifts the Deformable baseline the speedups divide by.

## Caveats

- **Absolute baseline vs Part 1.** The in-session baseline (detr 36.7 ms p50) is below the
  Part 1 CSV figure (~77.8 ms). Both are T4; the gap is most plausibly the input size (the
  matrix uses 640×640; Part 1's number was at the larger native ~800px input — 640² is ~0.48×
  the pixels) plus p50-vs-mean. **Cite the relative speedups** (robust); reconcile input size
  before quoting absolute numbers across sections.
- **mAP not in the matrix** (latency only). `+compile+amp` is lossy (FP16 + inductor fp
  reordering) — validate mAP before declaring it the deployment config (see "Obtaining mAP").
- **TensorRT** is measured standalone (ONNX→trtexec, `verify_onnx_trt`): installing
  `torch_tensorrt` breaks torchvision on Colab, so it is not a matrix config.

## Deployment recommendation

**`+compile+amp`** — 3.2–3.4× on detr/conditional/dab, 2.16× on Deformable, one line of code,
whole-model cudagraphs. Pending the mAP check below.

## Obtaining mAP for the best run

Use the same process as the Part 1 baseline — `utils.coco_eval.evaluate_map` + `detr_adapter`
on the 2000-image subset — applied to the best config:

```python
from utils.coco_eval import evaluate_map, detr_adapter
from utils.coco_loader import get_coco_val_subset
from optim.detr_acceleration.op_configs import build_config_model, get_input

x, _ = get_input()
ds = get_coco_val_subset(n_images=2000)

base = build_config_model("detr_r50", "baseline", x)[0]
print("baseline      mAP:", evaluate_map(base, ds, output_adapter=detr_adapter)["mAP"])

best = build_config_model("detr_r50", "+compile+amp", x)[0]
print("+compile+amp  mAP:", evaluate_map(best, ds, output_adapter=detr_adapter)["mAP"])
```

Or simply `python -m optim.detr_acceleration.verify_compile detr_r50 --map`, which prints
baseline / `+compile` / `+compile+amp` mAP and flags any drop > 0.3.

**Notes:** (1) the mAP subset is native ~800px (variable size), so the 640-specialised compiled
graph recompiles/falls back to eager per shape — slow but the numbers are valid; for a fast,
clean accuracy proxy evaluate `+amp` (FP16 is the only meaningful numeric change; compile is
~numerically equivalent). (2) `detr_adapter` is softmax-based — clean for detr/conditional,
underestimates absolute mAP for dab (sigmoid head), but the baseline→config **drop** is valid
either way (the bias cancels in the delta). Accept ≤0.3 mAP drop.
