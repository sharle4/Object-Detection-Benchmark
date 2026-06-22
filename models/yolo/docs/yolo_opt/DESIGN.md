# YOLO-Opt — design rationale

A detector designed against the empirical profile from `ANALYSIS.md`, not
against another benchmark. Every choice below has (a) a measured cost
that motivates it, and (b) a published precedent.

## Design objectives, ranked

1. **Minimise wall-clock latency at batch 1 on commodity GPUs** (RTX 3060+).
2. **Keep mAP within −1.0 of YOLOv11s** at the same resolution.
3. **Quantize losslessly to INT8** — every op chosen must be INT8-friendly.
4. **Single forward graph at deploy time** — no auxiliary branches, no
   if-statements, no Python-side post-processing beyond a top-K + cast.

## What I keep from each version

| From       | What                                               | Why                                                                            |
|------------|----------------------------------------------------|--------------------------------------------------------------------------------|
| YOLOv5     | Single split-then-bottleneck per stage (lean CSP)  | Smallest Concat/Slice bucket in the profile (§2, §5 of ANALYSIS)               |
| YOLOv8     | Anchor-free, decoupled cls/reg head                | Removes anchor matching cost, simplifies INT8 (no per-anchor offsets)          |
| YOLOv9     | Auxiliary PGI supervision at training time only    | Train-time only — zero inference cost, recovers some mAP from the slimmer neck |
| YOLOv10    | Consistent dual assignments → NMS-free inference   | Kills the 0.6–1.2 ms NMS tax at bs=1 (§6 of ANALYSIS)                          |
| YOLOv11    | SPPF kept; C2PSA dropped, replaced by SE on P5 only | Most of the attention win at 1/100 the FLOPs (§7 of ANALYSIS)                  |

## What I drop

| Drop                   | Cost measured                                     | Replacement                                                          |
|------------------------|---------------------------------------------------|----------------------------------------------------------------------|
| SiLU everywhere        | 8–15 % CUDA time, unfused in torch.ao             | **ReLU6** in backbone (bounded → quantizes losslessly), HardSwish allowed in head |
| C2f n-way split        | Inflates Concat + BN buckets                      | Single-split RepBlock stack                                          |
| C3k2 / extra branches  | More Add traffic                                  | **Re-parameterised** to a single 3×3 at deploy                       |
| C2PSA (v11 attention)  | Memory-bound MatMul, ~3 % wall time, no fused kernel | SE channel-attention at P5 only (one GAP + 2 FCs + sigmoid)        |
| DFL with `reg_max=16`  | Softmax over 16 bins ×4 ×HW per scale             | `reg_max=8` → halves softmax cost, < 0.1 mAP drop                    |
| NMS (torchvision)      | 0.6–1.2 ms CPU sequential                         | v10 one-to-one inference head                                        |
| Anchor decoders        | Per-anchor offsets break per-tensor INT8 scaling  | Anchor-free                                                          |

## Operator-level choices

### Activation: ReLU6 in trunk, HardSwish in head only

The trunk is where the cost is. ReLU6 is `min(max(x,0),6)` — fully
representable as a single fused conv epilogue in fbgemm, qnnpack, cuDNN,
**and** TensorRT, and it is bounded, which means the per-tensor activation
histogram has a small dynamic range → fewer wasted INT8 levels.

The detect head uses HardSwish (Howard et al. *MobileNetV3*, ICCV 2019)
because the regression branch benefits from a smooth gradient near zero
and the head's runtime is small enough that the extra op cost doesn't show.

### Convolution: re-parameterised 3×3 (RepConv)

At training time each RepConv is a 3-branch module:

```
  RepConv(c_in, c_out, stride=s):
      branch_3x3:  Conv3x3 + BN
      branch_1x1:  Conv1x1 + BN
      branch_id :  BN              (only if s==1 and c_in==c_out)
  out = ReLU6( branch_3x3(x) + branch_1x1(x) + branch_id(x) )
```

At deploy time the three branches collapse to one Conv3x3 + bias via
algebraic fusion (`reparam.py`). The deployed module has the same FLOPs
and parameters as a plain Conv3x3 — but trained with the gradient flow
of a three-branch network.

Precedent: Ding et al. *RepVGG: Making VGG-style ConvNets Great Again*,
CVPR 2021; Vasu et al. *MobileOne*, CVPR 2023.

Profiling consequence: the Add bucket and the BN bucket both vanish in the
deployed graph, recovering 7–15 % of total latency for free.

### Block: lean RepBlock (no nested CSP)

```
  RepBlock(c, n):
      pre  = Conv1x1(c, c)            # channel reorder, cheap
      body = Sequential(RepConv(c, c) for _ in range(n))
      post = Conv1x1(c, c)            # mixing
      out  = post(body(pre(x)))       # **no concat, no split**
```

This is the v5-style "one residual path per stage" idea pushed to its
INT8-friendly limit — no concatenations, every tensor visited once.
ShuffleNet V2 G1 (equal channel widths minimise MAC) applies directly here.

### Downsampling: stride-2 RepConv, not MaxPool

MaxPool is memory-bound and has no INT8 acceleration. A stride-2 3×3
RepConv folds the downsample into a fused INT8 Tensor-Core conv.

### Neck: PAN with two paths, no BiFPN

PAN (top-down then bottom-up) has the smallest static graph among modern
necks. BiFPN adds learned weighted skips that the profiler shows as extra
Adds; on a 'small' model the mAP delta is < 0.3 — not worth the cost.

P3 (80×80), P4 (40×40), P5 (20×20) outputs only — same as v8/v11.

### Attention: SE on P5 only

Single Squeeze-and-Excitation module (Hu et al. CVPR 2018):
`GAP → Linear(c → c/16) → ReLU → Linear(c/16 → c) → Sigmoid → mul`.
Cost: ≈ 0.05 ms at 20×20×512. Recovers the inter-channel context that the
C2PSA was buying without the 2–4 % MatMul tax.

### Head: v10 dual-assignment, one-to-one at deploy

Training graph has two parallel heads sharing the same backbone+neck
features:
- **`head_o2m`** — one-to-many TAL matching (Feng et al. *TOOD* 2021),
   high recall, multiple positives per GT. Used for gradient.
- **`head_o2o`** — one-to-one Hungarian matching (Carion et al. *DETR*
   2020), exactly one positive per GT. Used for *both* gradient and
   inference.

Wang et al. 2024 (YOLOv10 §3.1) show this lets you remove NMS without an
mAP cost on COCO. At deploy the `head_o2m` branch is *deleted* (not just
skipped — physically removed from the module list).

### DFL: `reg_max=8`

Li et al. *Generalized Focal Loss*, NeurIPS 2020 — predict each bbox
coordinate as a distribution over `reg_max+1` bins, take expectation.
Default in v8+ is `reg_max=16`. Halving it halves the softmax compute and
the regression-head channel count (`4 × (reg_max+1)`) without measurable
mAP loss for objects ≥ 8 px (the regime that matters for high-FPS).

## End-to-end inference graph (deploy)

```
INPUT (1, 3, 640, 640)  [INT8]
  │
  ├── Stem: RepConv 3×3 s2 c=32                                  → 320×320×32
  ├── S1:   RepConv 3×3 s2 c=64        → RepBlock(c=64,  n=2)    → 160×160×64
  ├── S2:   RepConv 3×3 s2 c=128       → RepBlock(c=128, n=4)    →  80×80×128   ── P3
  ├── S3:   RepConv 3×3 s2 c=256       → RepBlock(c=256, n=4)    →  40×40×256   ── P4
  └── S4:   RepConv 3×3 s2 c=512 → SPPF → RepBlock(c=512, n=2) → SE → 20×20×512 ── P5
                                                                     │
                                Neck (PAN, all RepBlocks):           │
                                P5 ↑ + P4 → RB×2 → P4'  ────────────┘
                                P4'↑ + P3 → RB×2 → P3' ─────► HEAD(P3')
                                P3'↓ + P4'→ RB×2 → P4''─────► HEAD(P4'')
                                P4''↓+ P5 → RB×2 → P5' ─────► HEAD(P5')

  HEAD (per scale, one-to-one only at deploy):
      cls : DWConv3×3 → PWConv1×1 → HardSwish → Conv1×1(c, nc)
      reg : Conv3×3 → Conv3×3 → HardSwish → Conv1×1(c, 4*(reg_max+1))
      → softmax over reg_max+1 bins → expectation → bbox (cx,cy,w,h)
      → top-K (K=300) → final boxes  (no NMS)
```

## Target budget (RTX 3060, FP32 baseline → INT8 TRT goal)

| stage             | FP32 ms (estimate) | INT8 TRT ms (target) |
|-------------------|-------------------:|---------------------:|
| Backbone          |               3.2  |                  0.9 |
| Neck              |               1.4  |                  0.4 |
| Head + DFL        |               0.5  |                  0.2 |
| (NMS — *removed*) |                  — |                    — |
| **End-to-end**    |          **5.1**   |             **1.5**  |

mAP target: ≥ YOLOv11s − 0.8 on COCO val2017 (≈ 46.0 mAP50-95).

If those budgets hold, the result is 4–6× faster than YOLOv11s on the
same GPU at the same mAP class — which is the whole point of the
exercise.

## What this design will *not* be best at

- **Tiny-object recall on small images** (< 320 px). The SE-only attention
  and `reg_max=8` both trade tiny-object precision for speed.
- **CPU-only inference**. RepConv folds away BN/skip cost but cannot
  recreate Tensor Cores. For mobile-CPU deployment add a depthwise
  variant of RepBlock and switch to qnnpack.
- **Training stability at very low batch sizes**. The dual-head loss adds
  variance; v9's PGI auxiliary head (training-only) can compensate but is
  not in the v0 of this design.

## References specific to the new design

- Ding et al. *RepVGG.* CVPR 2021. — RepConv fusion math.
- Vasu et al. *MobileOne.* CVPR 2023. — over-parameterised training, identical deploy graph.
- Howard et al. *Searching for MobileNetV3.* ICCV 2019. — HardSwish/ReLU6 cost & accuracy.
- Hu, Shen, Sun. *Squeeze-and-Excitation Networks.* CVPR 2018. — SE attention.
- Feng et al. *TOOD: Task-aligned One-stage Object Detection.* ICCV 2021. — TAL matching.
- Carion et al. *DETR.* ECCV 2020. — Hungarian one-to-one matching.
- Li et al. *Generalized Focal Loss.* NeurIPS 2020. — DFL.
- Wang et al. *YOLOv10.* arXiv:2405.14458, 2024. — consistent dual assignments.
- Plus everything cited in `ANALYSIS.md`.
