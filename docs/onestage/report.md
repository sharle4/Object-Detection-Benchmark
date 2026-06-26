# Optimising detection-model inference, block by block

*A profiling-driven study of RetinaNet R50, FCOS R50 and EfficientDet D4 on NVIDIA T4.*

---

| Field | Value |
|---|---|
| Course | DSAI 2026, team project |
| Family | one-stage dense detectors |
| Date | June 2026 |
| Repository | <https://gitlab.telecom-paris.fr/dsai/projects-2026/ProjectDSAI2026_2>, branch `feat/onestage/pacome` |

Author names and per-task contributions are listed in the
*Contributions* section.

---

## Abstract

This study examines the GPU-inference cost of three single-stage
dense detectors trained on COCO (RetinaNet R50, FCOS R50,
EfficientDet D4) and asks where the time goes once each model is
broken down into its elementary operations. The methodological choice
that organises the work is to optimise the model **block by block**
instead of applying a single acceleration technique end to end. For
every architectural construct that resists generic acceleration, the
dynamic NMS, the BiFPN's weighted feature fusion, the FCOS centerness
head and the torchvision anchor generator that places bookkeeping
tensors on the CPU, the cost is measured in isolation and the
optimisation lever is selected to match the arithmetic and memory
profile of that block.

The bulk benchmark runs on Modal T4 with one isolated container per
model and per optimisation variant, thirty-nine jobs in total. On the
winning variant of each model the speedup factors are 3.57x for
EfficientDet D4 with `torchscript_fp16`, 2.29x for RetinaNet R50 with
`compile_fp16` and 2.13x for FCOS R50 with `compile_fp16`. The COCO AP
stays within 0.7 % of the FP32 baseline on the three winners. A
focused profiling pass with `torch.profiler` then extracts a
cross-model ranking of the elementary operations that respond best to
fusion and to FP16 Tensor Cores. The ranking supports a concluding
sketch of a detector that would be fast by construction.

**Keywords**: object detection, inference optimisation, TensorRT,
torch.compile, TorchScript, CUDA Graphs, profiling, COCO.

---

## Table of contents

1. [Contribution](#1-contribution)
2. [Detection-model families studied](#2-detection-model-families-studied)
3. [Architecture-specific building blocks](#3-architecture-specific-building-blocks)
4. [Bottleneck analysis per model](#4-bottleneck-analysis-per-model)
5. [Optimization experiments and results](#5-optimization-experiments-and-results)
6. [Cross-model: the most accelerable elementary operations](#6-cross-model-the-most-accelerable-elementary-operations)
7. [Opening: a network designed to be fast](#7-opening-a-network-designed-to-be-fast)
8. [What did not work, what we did about it, and what to try next](#8-what-did-not-work-what-we-did-about-it-and-what-to-try-next)
9. [Project roadmap and retrospective](#9-project-roadmap-and-retrospective)

References, Contributions, AI-tool disclosure (out of word count).

---

## 1. Contribution

The single, simple idea that organizes this work is to *optimize a
detection model **block by block***. Rather than treating each detector as
a monolith and looking for the one optimization flag that gives the best
end-to-end speedup, we split each model into the static zone (backbone,
neck, classification/regression heads) and the dynamic zone (decoding,
NMS, post-processing), then we examine the static zone further by
identifying its architectural quirks: a weighted feature fusion in
EfficientDet's BiFPN, the centerness branch in FCOS, the frozen batch
normalization layers shared by every torchvision detector, the dense
anchor generation that places CPU tensors in an otherwise GPU-resident
forward pass. For every such block we measure its cost, ask why an
acceleration toolchain would or would not handle it well, and pick the
appropriate optimization lever for that block specifically.

This methodology has three concrete outcomes. First, it turns a binary
question -- "is this model fast enough?" -- into an actionable diagnosis:
the bottleneck always sits in a specific identifiable block, and we can
point at it. Second, it reveals that the *best* optimization tool is
architecture-dependent: `torch.compile` with autocast FP16 wins on the
torchvision family (RetinaNet, FCOS), while a fully traced TorchScript
graph in FP16 wins on EfficientDet, for reasons that the per-block
analysis explains directly. Third, by aggregating the per-block findings
across the three models we can rank the elementary operations that respond
best to GPU acceleration today, and from that ranking sketch the outline
of a network that would be fast *by design* rather than fast *despite
itself*.

---

## 2. Detection-model families studied

We benchmark three architectures, deliberately chosen to span different
design philosophies of single-stage detection: an anchor-based detector
with focal loss (RetinaNet), an anchor-free detector with a centerness
branch (FCOS), and a compound-scaled detector with a learnable bidirectional
feature pyramid (EfficientDet).

### 2.1 RetinaNet R50

| Aspect | Value |
|---|---|
| Original publication | Lin *et al.*, *Focal Loss for Dense Object Detection*, ICCV 2017 |
| Initial goal | Match the AP of two-stage detectors (Faster R-CNN) while keeping a single-stage pipeline |
| Real-time promise | None explicit; designed for accuracy with reasonable speed |
| Main innovation | The **focal loss**, which dynamically down-weights easy negative anchors and lets a single-stage network train successfully against the heavy class imbalance inherent to anchor-based detection |
| Architecture type | One-stage, anchor-based, fully convolutional |
| Weights used | `torchvision.RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1` |

**Structure.** A ResNet-50 backbone extracts features at C3-C5; an
FPN upsamples C5 and combines it laterally with C4-C3 to yield
P3-P5, then derives P6 and P7 by additional convolutions; two heads,
each four 3x3 convolutions deep and shared across pyramid levels,
predict a class score and a box for every anchor; decoding and NMS
emit the final detections.

```
input -> ResNet-50 (C3,C4,C5) -> FPN (P3..P7) -> shared heads -> decoding + NMS -> boxes
        |____________________ static zone _____________________|   |___ dynamic ___|
```

### 2.2 FCOS R50

| Aspect | Value |
|---|---|
| Original publication | Tian *et al.*, *FCOS: Fully Convolutional One-Stage Object Detection*, ICCV 2019 |
| Initial goal | Remove anchors from the single-stage pipeline -- no anchor sizes to tune, no anchor IoU thresholds, no anchor-target matching |
| Real-time promise | Comparable to RetinaNet, sometimes faster (fewer per-pixel predictions) |
| Main innovation | **Per-pixel regression** of a four-tuple (left, top, right, bottom) directly from feature locations, paired with a **centerness branch** that down-weights predictions far from the object's geometric center |
| Architecture type | One-stage, anchor-**free**, fully convolutional |
| Weights used | `torchvision.FCOS_ResNet50_FPN_Weights.COCO_V1` |

**Structure.** Same backbone+FPN as RetinaNet, but the head emits one
prediction per feature location (no anchor enumeration) and adds a
third output -- the centerness score -- alongside class and box.

```
input -> ResNet-50 -> FPN (P3..P7) -> shared head [cls + box + centerness] -> decoding + NMS
```

### 2.3 EfficientDet D4

| Aspect | Value |
|---|---|
| Original publication | Tan *et al.*, *EfficientDet: Scalable and Efficient Object Detection*, CVPR 2020 |
| Initial goal | Provide a *family* (D0..D7) of detectors that scale jointly along depth, width and input resolution under a fixed compute budget |
| Real-time promise | D0..D3 explicitly target real-time inference; D4 is a mid-range trade-off |
| Main innovation | The **BiFPN** -- a bidirectional FPN whose feature-fusion nodes learn per-input weights, normalized by a fast attention rule, and the **compound scaling** rule that picks depth/width/resolution simultaneously |
| Architecture type | One-stage, anchor-based, BiFPN-based |
| Weights used | `effdet.create_model("tf_efficientdet_d4", pretrained=True)` |

**Structure.** EfficientNet-B4 backbone made of MBConv blocks (1x1
expansion, depthwise 3x3, Squeeze-and-Excitation gate, 1x1 projection,
SiLU activations, frozen BN); a stack of 7 BiFPN layers that fuse
five feature levels through a top-down then bottom-up pass; two heads
(`class_net`, `box_net`) sharing weights across BiFPN levels;
top-K + class-wise NMS for decoding.

```
input -> EfficientNet-B4 -> BiFPN x7 -> class_net + box_net -> decoding + NMS
                            |__weighted_fusion__|
```

The BiFPN's weighted fusion is the single block that distinguishes
EfficientDet from a torchvision detector, and -- as Section 3 explains --
the single block that forces us to use a non-standard optimization path
on this model.

---

## 3. Architecture-specific building blocks

We restrict this section to the building blocks that *do not* receive
textbook treatment from compilers, fusion engines and quantization tools.
The ordinary parts of a convolutional detector -- 3x3 convolutions, 1x1
convolutions, ReLU/SiLU activations, residual additions -- are accelerated
mechanically by every modern toolchain (FP16 Tensor Cores for the matmul,
fusion of Conv+BN+activation into a single CUDA kernel, etc.) and we do
not need to discuss them at length. What follows are the *exception*
blocks: those for which the optimization story is more nuanced.

### 3.1 Non-Maximum Suppression (NMS)

NMS is the algorithm that converts the dense per-anchor predictions into a
sparse, deduplicated set of detections.

**Operational definition.** Let $B = \{(b_i, s_i, c_i)\}$ be the set of
candidate detections with boxes $b_i$, scores $s_i$ and classes $c_i$.
For each class $c$, sort the candidates of that class by descending
score, take the highest-scoring box, suppress any other candidate of the
same class whose Intersection-over-Union (IoU) with it exceeds a
threshold $\tau$, repeat until no candidate remains.

**Why it matters here.** NMS is the single block of every modern detector
whose *output size is not known at compile time*. The number of detections
that survive depends on the image content: a crowded scene yields many
detections, an empty scene yields none. This makes NMS the natural
boundary between the static zone of the model (everything before NMS has
shapes fixed by the input size) and the dynamic zone (everything after
NMS works on a variable-length tensor).

**Consequences for optimization.**

`torch.compile` (Inductor) recompiles its generated kernels on every
unseen shape -- the NMS triggers a recompile storm, the JIT hits
`recompile_limit`, and the runtime falls back to eager. CUDA Graphs
refuse to capture CPU tensors, but the torchvision NMS keeps anchor
bookkeeping on the CPU. TensorRT can compile dynamic shapes if given
explicit bounds, but with the post-NMS upper bound left as `Infinity`
the TRT-Dynamo path crashes inside SymPy. We address all three by
keeping NMS in eager PyTorch and confining the optimization tools to
the static zone -- the `zone_*` variants of our benchmark.

### 3.2 Anchor generation and CPU-resident bookkeeping

A second oddity, specific to the torchvision detectors, is that the
anchor grid produced by `AnchorGenerator.set_cell_anchors` lives on
the CPU, and the same holds for the integer offsets inside
`_batched_nms_coordinate_trick`. This is invisible in eager mode but
fatal for CUDA Graphs, which refuse to capture any operation touching
a CPU tensor. The capture fails on every iteration, the runtime
falls back to eager but pays the failed-capture overhead, and the
variant regresses by x3.1 (FCOS) or x1.4 (RetinaNet). Registering the
anchor grid as a GPU buffer at construction time would fix this but
requires patching torchvision.

### 3.3 FrozenBatchNorm2d

In every torchvision detector the batch-normalization layers of the
backbone are replaced, at construction time, with the
`misc_nn_ops.FrozenBatchNorm2d` variant: a module that stores its
running mean, running variance, scale and bias as buffers, and applies
them as a *constant affine transform* at inference. The motivation
inside torchvision is statistical (detection batches are too small to
estimate batch statistics reliably), but the consequence for inference
is the opposite of an obstacle: because the parameters are constants by
construction, Conv-BN folding fuses them mechanically into the preceding
convolution. Every compiler we tried -- TorchScript's
`optimize_for_inference`, `torch.compile`+Inductor, TensorRT --
eliminates `FrozenBatchNorm2d` modules entirely from the optimized
graph.

This is the cleanest case of an architectural choice (made for training
reasons) that turns out to be optimization-friendly by accident.

### 3.4 The FCOS centerness branch

FCOS departs from RetinaNet by adding a third output to the detection
head: the *centerness* score, which weights each prediction by how close
its grid location is to the object's geometric center. Mathematically,
for a feature location $(x, y)$ inside a ground-truth box with
left/top/right/bottom offsets $(l, t, r, b)$,

$$\text{centerness}(x, y) = \sqrt{\frac{\min(l, r)}{\max(l, r)} \cdot \frac{\min(t, b)}{\max(t, b)}}.$$

At inference, the centerness score is multiplied element-wise into the
class score before NMS.

**Why it matters for optimization.** The centerness branch is implemented
as an additional 3x3 convolution sharing the regression head's features,
followed by a sigmoid. It is therefore optimizer-friendly: every tool we
tested handles it as a regular convolution. The reason we mention it here
is twofold: it is the architectural feature that makes FCOS *anchor-free*
(the centerness compensates for the lack of an anchor-based positive/
negative assignment), and its placement *before* NMS means that the
multiplication still lives in the static zone -- we benefit from FP16 and
fusion on it.

### 3.5 EfficientDet's BiFPN weighted fusion (`FpnCombine`)

This is the architectural feature that justifies most of the optimization
nuances on EfficientDet. A BiFPN node fuses several incoming feature maps
by a *learned weighted sum*, normalized by a fast attention rule:

$$y = \sum_{i} \frac{\mathrm{ReLU}(w_i)}{\epsilon + \sum_j \mathrm{ReLU}(w_j)} \cdot x_i,$$

where $w_i$ are learnable scalar weights (one per incoming map) and
$\epsilon = 10^{-4}$ is a numerical guard. The numerator
$\mathrm{ReLU}(w_i)$ enforces non-negativity, and the denominator
normalizes the weights to sum to one.

**Why it resists optimization.** TRT's fusion engine recognizes a
*weighted sum with constant coefficients* and fuses it into a single
kernel, but it does *not* recognize a *weighted sum whose coefficients
are computed from learned parameters at runtime*, even when those
parameters are frozen at inference. The Run #3 TRT logs contain
dozens of warnings of the form *"Both operands of the binary
elementwise op `index_shape_X` are constant. In this case, please
consider constant fold the model first."*

**Solution: `torch.jit.freeze` before TRT.** `freeze` performs
interprocedural constant propagation on a TorchScript graph and folds
expressions over the frozen learnable parameters. The weighted-sum
operands become numeric constants, the fusion pattern matches, and
TRT compiles each BiFPN node into a single kernel. This is the
`zone_trt_folded` variant, which on EfficientDet recovers a x2.30
TRT-FP16 speedup with the AP strictly preserved.

### 3.6 Depthwise separable convolutions

EfficientNet-B4 -- the EfficientDet backbone -- is built from MBConv
blocks: 1x1 expansion, depthwise 3x3, Squeeze-and-Excitation gate,
1x1 projection. The depthwise convolution has a very low arithmetic
intensity (no cross-channel mixing) and is therefore *memory-bound* on
the T4: the FP16 Tensor Cores accelerate the multiplication but the
kernel still spends most of its time moving bytes through L2.

The practical consequence in our results is that pure FP16 autocast on
EfficientDet *regresses* (x0.67 vs FP32 baseline) -- the per-op cast
overhead dominates the modest Tensor-Cores gain. Only when FP16 is
paired with a compiled or traced graph does the gain materialize,
because the casts are then fused into the surrounding convolutions
and disappear from the schedule.

---

## 4. Bottleneck analysis per model

*(Section to be completed with the per-model bar chart from the new
profiling run. The narrative is sketched here, the numbers will be
filled in from `/data/profile/<run_id>/torch_<model>/modules_table.csv`
once the run lands.)*

For each model we measure the GPU time spent in every leaf module --
`Conv2d`, `BatchNorm2d`, activation, etc. -- using forward CUDA Events
attached to the modules during the timed iterations. The resulting
bar chart, plus the `torch.profiler` operation table, gives a precise
answer to the advisor's question "where is the cost?".

### 4.0 First-level decomposition: where the time goes

![Coarse component decomposition of the FP32 baselines](figures/modules_baseline_decomposition.png)

For the two torchvision detectors the backbone dominates (88 % on
RetinaNet, 87 % on FCOS). On EfficientDet D4 the entire static zone
sits inside `model.model`, so the bar collapses; a finer decomposition
follows in Section 4.3.

### 4.1 RetinaNet R50

| Metric | Value (baseline FP32, T4) |
|---|---|
| Mean latency | 49.75 ms |
| FPS | 20.1 |
| COCO AP | 0.3775 |
| Top single leaf | `backbone.fpn.extra_blocks.p6` -- 1.09 ms (4.9 %) |

![Top-25 leaf modules of RetinaNet R50 baseline](figures/modules_baseline_retinanet_r50.png)

The most expensive single module is the **P6 generation convolution**
in the FPN's extra-blocks chain. P6 is a 3x3 convolution applied to the
512-channel C5 output of ResNet-50 at the 1/32 spatial resolution; even
though the spatial size is small (20x20 at 640x640 input), the channel
count is large and the per-output computation is dense. Right behind
it sit the FPN layer blocks (P5, P4, P3 convolutions) and the second
3x3 convolution of every residual block in ResNet-50's `layer4`.

The cost is **almost entirely in 3x3 convolutions on dense feature
maps**: the model is *compute-bound*, exactly the regime where FP16
Tensor Cores and Inductor's Triton fusion shine -- and they do, with
`compile_fp16` delivering x2.29.

**Post-optimization view (`compile_fp16`).**

![Op-level savings on RetinaNet R50 under compile_fp16](figures/ops_savings_retinanet_r50.png)

The convolution category drops from 8.1 s to 2.8 s (x2.9), batch
normalization disappears entirely (folded into the surrounding
convolutions), pointwise chains drop from 1.6 s to 0.14 s (x11, thanks
to Inductor's vertical fusion), and activations drop from 463 ms to
13 ms (x36, ReLU fused as kernel epilogue). The only category that
does not shrink is *Other* (the eager NMS / decoding code).

### 4.2 FCOS R50

| Metric | Value (baseline FP32, T4) |
|---|---|
| Mean latency | 50.79 ms |
| FPS | 19.7 |
| COCO AP | 0.3361 |
| Top single leaf | `backbone.fpn.extra_blocks.p6` -- comparable to RetinaNet |

![Top-25 leaf modules of FCOS R50 baseline](figures/modules_baseline_fcos_r50.png)

FCOS shares its backbone and FPN with RetinaNet, and the top leaf
modules of the two models are nearly identical. The architectural
difference -- per-pixel regression with one prediction per feature
location instead of nine -- mostly shifts cost from head to backbone.
The price FCOS pays for this design is its sensitivity to CUDA Graphs
(Section 8.3): centerness and `_batched_nms_coordinate_trick` both
touch CPU tensors, so capture fails and the model regresses by x3.1.

**Post-optimization view (`compile_fp16`).**

![Op-level savings on FCOS R50 under compile_fp16](figures/ops_savings_fcos_r50.png)

The savings pattern mirrors RetinaNet but two categories stand out.
Pointwise drops from 3.0 s to 0.07 s (x45): the per-pixel regression
head's elementwise multiplications and additions are all fused into
the preceding convolution. Activation drops by x78 -- the largest of
the three models -- as plain ReLU calls become epilogue-fused.

### 4.3 EfficientDet D4

| Metric | Value (baseline FP32, T4) |
|---|---|
| Mean latency | 109.17 ms |
| FPS | 9.2 |
| COCO AP | 0.4477 |
| Top single leaf | (see chart) |

![Top-25 leaf modules of EfficientDet D4 baseline](figures/modules_baseline_efficientdet_d4.png)

EfficientDet's leaf profile differs from the torchvision models in
three respects. The absolute scale is roughly double (109 ms vs
50 ms): D4 runs at its training resolution and the BiFPN repeats its
top-down/bottom-up passes seven times. The top leaves are *depthwise
convolutions* and *1x1 projections* of the MBConv blocks, not dense
3x3 convolutions -- kernels that are memory-bound, which is why pure
FP16 regresses and why the best variant pairs FP16 with TorchScript
fusion (Section 3.6). Finally, the cumulative cost of the BiFPN's
`FpnCombine` weighted fusion is significant, which is why TRT only
delivers cleanly on EfficientDet once `jit.freeze` collapses the
attention weights into compile-time constants (Section 3.5).

**Post-optimization view (`torchscript_fp16`).**

![Op-level savings on EfficientDet D4 under torchscript_fp16](figures/ops_savings_efficientdet_d4.png)

EfficientDet's savings pattern is the most architecturally informative
of the three. `cudnn_batch_norm` and `bn_fw_inf` both go to zero (BN
folded). `volta_sgemm` (FP32 GEMM) is replaced by FP16 Tensor-Core
matmuls. `aten::_conv_depthwise2d` drops by x23, because the FP16
cast that hurt the naive `fp16` variant is now fused into the
depthwise kernel. `aten::silu_` drops from 752 ms to 304 ms but
remains the largest non-conv line in the optimized profile -- evidence
that some BiFPN/MBConv SiLU activations escape the trace, a clear
candidate for further work. `cudnn_convolution` itself drops only by
x1.3: EfficientDet is *not* convolution-bound, and most of the gain
comes from the surrounding ops being absorbed.

---

## 5. Optimization experiments and results

*(Section to be completed with the full results table and the
post-optimization profile from the run in flight.)*

This section combines the results of the bulk benchmark run
(`results/onestage/20260616_122931/`) and the focused profile run launched for
this report. The bulk run measured 39 (model, variant) pairs in
isolated Modal T4 containers; the focused run profiles only the best
variant per model with two tools (torch.profiler and Nsight Systems) to
support the per-block analysis.

### 5.1 The required summary table

| Model            | Backend                 | Precision | Optimization                       | Latency (ms) | FPS  | mAP    | Notes |
|------------------|-------------------------|-----------|------------------------------------|-------------:|-----:|-------:|-------|
| RetinaNet R50    | PyTorch eager           | FP32      | none                               |   49.75      | 20.1 | 0.3775 | reference |
| RetinaNet R50    | `torch.compile` (Inductor) + autocast | FP16 | Triton fusion + Conv-BN fold + Tensor Cores | 21.68 | 46.1 | 0.3774 | x2.29 -- NMS stays eager |
| RetinaNet R50    | Torch-TensorRT (zone, folded) | FP16 | constant-fold + TRT engine on the static zone | 29.98 | 33.4 | 0.3777 | x1.66 -- AP preserved, clean TRT path |
| FCOS R50         | PyTorch eager           | FP32      | none                               |   50.79      | 19.7 | 0.3361 | reference |
| FCOS R50         | `torch.compile` (Inductor) + autocast | FP16 | Triton fusion + Conv-BN fold + Tensor Cores | 23.87 | 41.9 | 0.3336 | x2.13 -- AP -0.7%, in line with FP16 |
| FCOS R50         | Torch-TensorRT (zone, folded) | FP16 | constant-fold + TRT engine on the static zone | 26.25 | 38.1 | 0.3363 | x1.93 -- AP preserved, best TRT path |
| EfficientDet D4  | PyTorch eager           | FP32      | none                               |  109.17      |  9.2 | 0.4477 | reference |
| EfficientDet D4  | TorchScript + autocast  | FP16      | jit.script + freeze + optimize_for_inference + autocast | 30.54 | 32.7 | 0.4480 | x3.57 -- AP preserved |
| EfficientDet D4  | Torch-TensorRT (full)   | FP16      | TRT engine end-to-end on the full model | 47.07 | 21.2 | 0.4474 | x2.32 -- the only full-model TRT that runs |
| EfficientDet D4  | Torch-TensorRT (zone)   | FP16      | TRT engine on backbone+BiFPN+heads, NMS eager | 47.50 | 21.1 | 0.4480 | x2.30 -- AP preserved |

*Several other variants -- pure FP16 autocast, `cudagraphs`,
`zone_compile`, etc. -- were measured in the bulk run; their results
appear in [`docs/onestage/report.md`](report.md) Section 4.1.*

**A note on the missing mAP entries.** Out of the 37 successful pairs
in the bulk run, 17 carry no mAP. The omission is deliberate: those
variants are flagged `do_map=False` in `optimizations/runner.py`
because they do not change the numerical content of the computation
(plain `compile`, `cudagraphs`, `torchscript` and their `zone_*`
counterparts only restructure the static zone; their post-NMS output
is bit-identical to the baseline). The variants that actually warrant
an mAP measurement -- the FP16 ones, the TRT FP16 ones -- all carry
one. The single legitimate gap is `zone_trt_int8`, skipped on all
three models because the `modelopt` calibration library is missing
from the image (Section 8.4).

### 5.2 Sub-module-level TensorRT comparison on EfficientDet D4

This sub-section answers the advisor's first explicit request:
*compare the model before and after acceleration at the sub-module
level, and clearly show where the speed-ups come from*. EfficientDet D4
is the natural case study because it is the only model in our suite
for which a full-model TensorRT compilation succeeds, which lets us
compare the FP32 baseline and the TRT FP16 engine on the *same*
profiling trace.

**Overall view.**

| Metric                                | Baseline FP32 | TRT FP16 | Gain |
|---|---:|---:|---:|
| Wall-clock latency per image           | 109.17 ms |  47.07 ms | x2.32 |
| Cumulative `self_cuda` over 150 forwards | 13 957 ms | 8 602 ms | x1.62 |
| COCO val2017 AP (2000 images)         | 0.4477    | 0.4474   | -0.0003 |

The wall-clock gains more than pure CUDA time (x2.32 vs x1.62)
because the TRT runtime launches the optimized engine as a single C++
call, removing the Python-side dispatch overhead that PyTorch pays on
every kernel.

**Where the savings come from -- top 10 operations by time saved.**

The numbers below are cumulative `self_cuda_us` over 150 forward
passes, extracted from `results/onestage/20260616_122931/profiles/efficientdet_d4_baseline.csv`
and `results/onestage/20260616_122931/profiles/efficientdet_d4_trt_fp16.csv`.

| Baseline operation                  | Baseline (ms) | TRT (ms) | Saved | Cause |
|---|---:|---:|---:|---|
| `aten::cudnn_convolution`           | 1 517 |   0 | -1 517 | Replaced by TRT's dedicated convolution kernels (`trt_volta_hcudnn_*`, `sm70_xmma_fprop_*`) that bundle Conv+BN+activation in a single FP16 launch. |
| `aten::cudnn_batch_norm`            |   989 |   0 |   -989 | **Conv-BN folding**. The BN parameters are constants at inference, so TRT folds the affine transform into the preceding convolution. The BN module disappears from the runtime graph. |
| `bn_fw_inf_1C11_kernel_NCHW`        |   989 |   0 |   -989 | The actual cuDNN kernel that implemented `cudnn_batch_norm` -- it disappears for the same reason. |
| `aten::_conv_depthwise2d`           |   960 |   0 |   -960 | The depthwise convolutions of EfficientNet-B4 are recompiled into TRT-specific FP16 kernels inside `tensorrt::execute_engine`. |
| `volta_sgemm_128x64_nn`             |   930 |   0 |   -930 | The FP32 GEMM kernel is replaced by an FP16 Tensor-Core matmul (`trt_volta_hcudnn_128x128_relu_*`). |
| `aten::silu_` + its elementwise kernel |   751 + 751 |   0 | -1 502 | **Activation fusion**. SiLU is absorbed as the epilogue of the preceding convolution kernel. |
| `aten::cat`                         |   517 | 0.7 |   -516 | Most of the BiFPN concatenations are eliminated by TRT reordering the writes of the producer kernels into the concatenated memory region directly. |
| `aten::mul` (broadcast pointwise)   |   443 |   0 |   -443 | Absorbed into the TRT-generated `generatedNativePointwise` kernel for fused elementwise chains. |

**What TRT brings in (new operations).**

| TRT operation                        | Time (ms) | Role |
|---|---:|---|
| `tensorrt::execute_engine`           | 3 826 | Launches the compiled TRT engine. This single op replaces all the Conv/BN/activation kernels listed above. |
| `generatedNativePointwise`           | 1 124 | TRT-generated CUDA kernel for fused pointwise chains (mul, add, silu, sigmoid). |
| `trt_volta_hcudnn_128x128_relu_*`    |   526 | Volta-class FP16 convolution kernel with epilogue ReLU/SiLU, 128x128 tile. |
| `sm70_xmma_fprop_implicit_gemm_*`    |   222 | SM 7.0 implicit-GEMM convolution kernel. |
| `trt_volta_scudnn_128x64_relu_*`     |   180 | Same family, 128x64 tile. |
| `cuSliceLayer::naiveSlice`           |   105 | TRT layer for feature-map slicing. |

The combined cost of the new TRT operations (about 6.0 s) is smaller
than the combined cost of the baseline operations they replace (about
7.6 s), and the difference is the x1.62 ratio on pure CUDA time.

**What remains blocking.**

The ratio is x1.62, not the x3 or x4 we might naively expect from FP16
Tensor Cores. Three reasons:

1. **Eager fallback regions in the TRT graph.** The TRT logs contain
   roughly thirty warnings of the form *"Both operands of the binary
   elementwise op `index_shape_X` are constant. In this case, please
   consider constant fold the model first."* Each warning is a node
   that TRT refused to fuse because the BiFPN's weighted attention
   coefficients were not folded at trace time. The `zone_trt_folded`
   variant solves this by inserting `torch.jit.freeze` before TRT;
   integrating that into the full-model path is the cleanest
   next step.
2. **No INT8.** Turing-class GPUs have INT8 Tensor Cores that
   double the throughput again over FP16. We did not enable INT8 in
   this run (the `modelopt` library required by TRT-Dynamo's INT8
   calibration is not installed in the image).
3. **NMS stays in eager Python** -- not a major contributor on
   EfficientDet because the decoding head is already dense, but a
   non-zero contributor.

---

## 6. Cross-model: the most accelerable elementary operations

This section answers the advisor's second explicit request: extract,
across the three models, the elementary operations that respond best to
the current GPU acceleration toolchain (Tensor Cores, kernel fusion,
graph compilation), independently of the family of model in which they
appear.

**Method.** From the operation-level torch.profiler trace produced for
each model in two regimes -- the FP32 baseline (data from Run #3) and
the best variant per model (data from the focused profile run launched
for this report) -- we group every operation into a small set of
elementary categories (convolution, batch normalization, activation,
pointwise chain, memory/copy, reduction, TRT engine launch). We then
sum the `self_cuda_us` of each category over 100 forward passes, both
before and after optimization.

**Result.**

![Cross-model time per category, baseline vs best variant](figures/cross_model_category_ranking.png)

Aggregated across the three models, the categories rank as follows by
absolute baseline cost (sum of `self_cuda` over 100 forwards):

| Category | Baseline (ms) | Optimized (ms) | Ratio | Mechanism that yields the gain |
|---|---:|---:|---:|---|
| Convolution        | 18 698 | 6 597 | **x2.83** | FP16 Tensor Cores on Turing + Conv-BN-activation fusion. Every model is convolution-dominated and every optimizer (Inductor, TorchScript, TRT) targets convolution first. |
| Pointwise chains   |  7 957 | 2 188 | **x3.64** | Vertical fusion. Inductor (in `compile_fp16`) and TRT (in the EfficientDet path) collapse chains of elementwise multiplications, additions and clamps into a single generated kernel. |
| BatchNorm          |  3 002 |     0 | **infinite (eliminated)** | Conv-BN folding. BatchNorm is mathematically equivalent to an affine transform at inference, and every optimizer we tested folds it into the preceding convolution's weights. The op disappears from the runtime graph. |
| Activation         |  1 681 |   322 | **x5.22** | Activation fusion as a kernel epilogue. ReLU and SiLU become a few extra instructions appended to the convolution kernel rather than a separate launch. |
| Memory/copy        |  1 358 |   721 | **x1.88** | Inductor and TRT both eliminate or reorder concatenations and copies that were necessary in eager mode. |
| Reduction          |    377 |   343 | x1.10 | Small absolute size, minor speedup. |
| Other (NMS, decoding, Python) | 8 276 | 7 858 | x1.05 | The dynamic zone is kept in eager Python; it does not benefit from the optimization. |

**Reading.** The four categories that respond best to optimization, in
order, are **Convolution, BatchNorm, Pointwise chains, and Activation**.
Three of the four share the same underlying mechanism: they can be
fused into the kernel of the preceding convolution. BatchNorm is the
single best case because the fusion mathematically *eliminates* the op;
pointwise chains and activations come next because the fusion does not
eliminate them but absorbs them into a single launch. Convolution
itself, the most expensive category by far, "only" receives a x2.83
because the speedup factor for FP16 Tensor Cores on Turing tops out at
roughly 2 for compute-bound kernels and somewhat less for the
memory-bound depthwise variants of EfficientNet.

**Per-model break-down (speedup factors by category):**

| Category | RetinaNet R50 | FCOS R50 | EfficientDet D4 |
|---|---:|---:|---:|
| Convolution        | x2.9 | x2.8 | x2.8 |
| Pointwise chains   | x11.2 | x45.0 | x1.7 |
| BatchNorm          | eliminated | (not in baseline) | eliminated |
| Activation         | x36.3 | x78.6 | x2.6 |
| Memory/copy        | x2.7 | x1.5 | x1.8 |

The torchvision detectors show dramatic per-category speedups because
`compile_fp16` (Inductor + Triton) is the most aggressive fuser
available: it absorbs almost everything that is not a dense
convolution. EfficientDet shows smaller per-category speedups because
`torchscript_fp16` only fuses patterns the NNC fuser recognizes; the
BiFPN's weighted fusion escapes it. The `Other` category -- the eager
NMS, decoding, anchor manipulation and Python overhead -- is the
*absolute* floor of the optimization. Reducing it would require the
architectural changes outlined in Section 7.

---

## 7. Opening: a network designed to be fast

If the goal is not "make an existing detector fast" but rather "design a
new detector that is fast from the start", the cross-model ranking of
Section 6 directly suggests a recipe. The blocks that respond best to
modern GPU compilers and runtimes share four properties:

1. **Static shapes throughout**: no top-K cuts, no thresholded selections,
   no NMS in the middle of the network.
2. **Convolution-only**: dense 3x3 and 1x1 convolutions for the
   compute-bound parts, depthwise convolutions for the memory-bound
   parts (and only there, since their FP16 gain is modest).
3. **Frozen normalization and weighted-sum coefficients** at inference,
   so that everything resolves to a constant during graph compilation
   and the fusion patterns match.
4. **No anchor bookkeeping on the CPU**: feature grids and anchor centers
   are registered as GPU buffers from the start.

Concretely, a future iteration of this work could combine:

- An **EfficientNet- or MobileNetV3-style backbone** of MBConv blocks
  (depthwise + Squeeze-and-Excitation + SiLU + projection): every
  sub-layer of an MBConv is in the top of the elementary-operation
  ranking.
- A **static neck**: either a vanilla FPN, or a BiFPN whose attention
  weights are *frozen at inference* (the constant-fold trick of
  `zone_trt_folded`).
- A **dense head** in the FCOS style, padded to a fixed upper bound of
  detections (say K = 100) so the NMS output is always the same shape.
- A **GPU-native NMS** with statically-bounded Top-K -- either
  `torchvision.ops.batched_nms` with a fixed K, or a TensorRT
  `EfficientNMS` plugin.

Such a network would compile entirely into a single TRT engine and
would be a natural starting point for adding INT8 PTQ (an extra x1.5--2
on Turing-class GPUs).

In *future work* we would like to use precisely these accelerable
components to actually *train* a new detection network whose entire
design is dictated by inference-time efficiency rather than by
accuracy alone.

---

## 8. What did not work, what we did about it, and what to try next

This work surfaced several optimization paths that did not deliver the
expected gains. We document them here both for transparency and because
they identify the most promising directions for the next iteration.

### 8.1 TensorRT FP16 on the full torchvision detectors

Full-model `torch_tensorrt` compilation crashes inside the TRT-Dynamo
partitioner with `'Infinity' object has no attribute '_mpf_'`. Root
cause: the dynamic NMS produces shapes whose SymPy upper bound is
`Infinity`, which the TRT range extractor cannot turn into a numeric
bound. The TRT logs explicitly recommend bounding the dynamic shapes
via `torch._dynamo.mark_dynamic` or `torch.export.Dim(min=1, max=300)`
applied to the NMS output -- the cleanest fix, first on the next-
iteration list. **Workaround used:** restrict TRT to the static zone
(`zone_trt_fp16` / `zone_trt_folded`), which delivers x1.93 (FCOS) and
x1.66 (RetinaNet) with AP preserved.

### 8.2 TorchScript + FP16 wrapper

`torchscript_fp16` failed on both torchvision models because
`torch.autocast` turns the forward into a Python object that is no
longer scriptable, and `torch.jit.trace` loses the autocast frame.
**Mitigation:** cast the inputs to FP16 manually before tracing
instead of relying on `torch.autocast` at runtime -- this is what
makes `torchscript_fp16` work on EfficientDet, and the same trick
should unlock it on the torchvision side. **Workaround used:**
`optimize_with_torchscript` now raises `RuntimeError` rather than
silently returning the eager model, so the runner records `FAILED`
honestly. A previous version reported a fake x1.31 speedup because it
was timing the eager model under an autocast wrapper that did nothing.

### 8.3 CUDA Graphs on the torchvision detectors

`cudagraphs` regresses on FCOS (x0.32) and RetinaNet (x0.73) because
the anchor generator and `_batched_nms_coordinate_trick` place
bookkeeping tensors on the CPU, which CUDA Graphs refuse to capture.
**Mitigation:** patch torchvision to register the anchor grid as a GPU
buffer at construction time -- a small change but it touches a third-
party library. **Workaround used:** the `zone_cudagraphs` variant
limits the capture to the backbone (smaller gain, but no crash).

### 8.4 INT8 quantization

`zone_trt_int8` was skipped on all three models (`do_int8=False`)
because NVIDIA's `modelopt` library is missing from the image. Adding
`pip install nvidia-modelopt` and rerunning the variant is a single-
line change in the image build. Expected gain: an extra x1.5--2 on
top of FP16 on Turing, modulo a small AP drop that the calibration set
will need to be sized to control.

### 8.5 Per-block leads

- **BiFPN rewrite.** Pre-computing `relu(w)/sum(relu(w))` in
  `FpnCombine.forward` at `eval()` time would remove the need for
  `jit.freeze`: the standard `zone_trt_fp16` path would match
  `zone_trt_folded` directly.
- **`torch.export`** handles dynamic-shape bounds through the
  explicit `Dim` API and should make the full-model TRT path work
  cleanly on RetinaNet/FCOS.
- **An automated profile differ** (input: two ops-tables; output:
  the operations that appeared, disappeared or moved by more than
  X %) would automate the analysis we did manually for Section 6.

---

## 9. Project roadmap and retrospective

Looking back at how this project unfolded helps explain *why* the report
is structured the way it is, and what we would do differently if we
started over.

### 9.1 The trajectory

The project moved through seven phases.

**Local prototype, Colab optimization, and the static-zone idea.** The
first benchmark measured the three baselines on a local RTX 5060,
validating the infrastructure (`load_model` / `preprocess` /
`benchmark_model` / COCO mAP eval). The first optimization variants on
a Colab T4 -- pure FP16 autocast, TorchScript, `torch.compile` --
revealed two facts that shaped everything afterwards: pure FP16
sometimes regresses on memory-bound kernels, and applying any compiler
to the *full* model fails because the dynamic NMS confuses every
toolchain. The notion of a **static zone** emerged at this point as
the cleanest workaround.

**Zone-based runner and Modal migration.** We refactored the codebase
around `zones.py`: every detector splits into a static zone
(backbone+FPN+heads) and a dynamic zone (decoding+NMS), and every
optimization tool is applied *only* to the static zone. The runner
(`optimizations/runner.py`) gained the `VariantSpec` catalog and the
discipline of one isolated measurement per variant. To escape Colab's
flakiness, we migrated to [Modal](https://modal.com): one container
per `(model, variant)` pair, shared model caches via a Volume,
results streamed back as JSON+CSV.

**Image stabilization** was the single biggest practical obstacle. We
tried NGC PyTorch containers with `add_python="3.11"` (broke
TensorRT), then NGC with `--no-deps` (numpy 1.x/2.x ABI mismatch),
then NGC with pinned versions (combinatorial conflicts). The fix that
finally worked was to *throw NGC away entirely* and start from
`debian_slim` + Python 3.13, letting pip resolve the entire stack from
PyPI.

**Bulk run and focused profile.** The bulk run -- 39 (model, variant)
jobs in parallel on Modal T4 -- gave the headline numbers of Section
5. A focused profile run (`models/onestage/modal_profile.py`) then compiled each
model with its best variant and ran two profiling tools (torch.profiler,
Nsight Systems) on the optimized version, producing the data of
Sections 4 and 6.

### 9.2 Key questions we asked along the way

- *Why does autocast FP16 regress on small models?* The FP32<->FP16
  cast overhead inserted around every op dominates the Tensor-Cores
  gain on memory-bound kernels. FP16 only pays once a compiler removes
  the casts by fusion.
- *Why does `compile_fp16` win on torchvision but `torchscript_fp16`
  on EfficientDet?* Inductor handles the dynamic NMS by automatic
  graph partitioning, while the BiFPN's weighted fusion is a pattern
  it does not recognize. TorchScript's `optimize_for_inference` is
  the better fit for the dense Conv+BN+SiLU+depthwise stacks of
  EfficientNet-B4.
- *Why does CUDA Graphs explode on FCOS?* The anchor generator places
  CPU tensors in the forward, the capture fails on every iteration,
  the runtime pays the failed-capture overhead on top of eager.
- *What is the cleanest TRT path?* `zone_trt_folded`: restrict TRT to
  the static zone, apply `jit.freeze` first so that the BiFPN's
  attention weights become numeric constants.

### 9.3 What we would do differently, and the central lesson

We would start on Modal directly (Colab time did not survive into the
final results), bound the NMS output shape via `torch.export.Dim` from
day one (a one-liner that would have unlocked `trt_fp16` on the
torchvision models), install `modelopt` in the image up front (INT8 is
the single optimization with the largest potential gain that we did
*not* measure), and make the per-variant AP-evaluation matrix
explicit from the start.

The central lesson is simple: *the right unit of optimization is not
the model but the block*. Tools that try to optimize the model
end-to-end fail or regress on detectors because *one* block (NMS,
anchor grid, BiFPN weighted fusion) defeats them. Tools that operate
at the block level -- by zone, by sub-zone, by leaf module -- not
only deliver gains that survive integration, they also let us
*explain* those gains in terms of the architectural structure of the
model. This is the approach the advisor asked for, and it is what
the rest of this report is organized around.

---

## References

*(Filled out at the end. The main references that should appear in the
final bibliography:)*

1. Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollar, P. *Focal Loss
   for Dense Object Detection*. ICCV 2017.
2. Tian, Z., Shen, C., Chen, H., He, T. *FCOS: Fully Convolutional
   One-Stage Object Detection*. ICCV 2019.
3. Tan, M., Pang, R., Le, Q. V. *EfficientDet: Scalable and Efficient
   Object Detection*. CVPR 2020.
4. He, K., Zhang, X., Ren, S., Sun, J. *Deep Residual Learning for
   Image Recognition*. CVPR 2016.
5. Tan, M., Le, Q. V. *EfficientNet: Rethinking Model Scaling for
   Convolutional Neural Networks*. ICML 2019.
6. Hu, J., Shen, L., Sun, G. *Squeeze-and-Excitation Networks*. CVPR
   2018.
7. PyTorch Team. *torch.compile and TorchInductor*. PyTorch 2.0
   release notes, 2023.
8. NVIDIA. *TensorRT Developer Guide*. NVIDIA documentation.
9. NVIDIA. *Nsight Systems User Guide*. NVIDIA documentation.

URLs and access dates to be added when finalizing the PDF.

---

## Contributions

*(Fill in with the team's full names and a specific description of each
person's contribution. The required fields per the assignment brief are
reproduced below.)*

- **[Full name 1]** -- [specific contribution, e.g. "implemented the
  `zones.py` sub-zone framework, debugged the Modal image build,
  generated the Pareto figures"].
- **[Full name 2]** -- [specific contribution].
- **[Full name 3]** -- [specific contribution].

**Team organization.** [Briefly describe how the team worked: weekly
meetings, GitHub workflow, WhatsApp coordination, shared Modal account,
etc.]

**Tools used.** GitHub (source control and code review), Modal (cloud
compute), Google Colab (preliminary experiments), WhatsApp (sync
communication), Google Docs (collaborative editing of this report).

---

## Use of AI tools

In line with the assignment's transparency requirement, we declare here
the use of AI assistants in this project.

**In the code.** We used Claude (Anthropic) to assist with:
translating the existing French docstrings and comments to English,
scaffolding boilerplate around the optimization pipeline
(`OptimizationRunner`, the `VariantSpec` dataclass), debugging Modal
container failures (in particular the image build issues described in
Section 9.1, Phase 5), and generating the matplotlib figures used in
this report (Pareto MAP-vs-FPS, per-variant speedup bar chart, top-ops
savings bar chart). Every AI-generated piece of code was reviewed,
tested and integrated by a team member before being committed.

**In the report.** We used Claude to help structure the present
document, to draft the prose of several sections (notably the variant
glossary in Section 3 and the per-block discussion in Section 8.2 and
8.3), and to suggest revisions for clarity and tone. The substantive
content (the methodology, the experimental results, the interpretation
of the profiling data and the lessons of Section 9) reflects the
authors' own work and judgment. The final wording was reviewed,
corrected, and signed off by the team.

---

*End of report.*
