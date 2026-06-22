# ANALYSIS — what the per-op timings mean, and why

This document explains how to read the output of `profile_ops.py` and
`benchmark.py`. Each section ties the empirical numbers to a specific result
or concept from the literature, so that the architectural choices you make
*after* this profiling step are grounded rather than guessed.

The empirical pattern you should expect to see (modulo your exact GPU) on
YOLOv5s–v11s @ 640×640, batch 1, FP32:

| op bucket     | typical CUDA-time share | regime                  |
|---------------|------------------------:|-------------------------|
| Conv          |               **55–70 %** | mixed (compute & mem)   |
| SiLU + Mul    |                **8–15 %** | **memory-bound**        |
| BN            |                 4–8 %    | memory-bound            |
| Add (residual)|                 3–7 %    | memory-bound            |
| Concat        |                 3–6 %    | memory-bound            |
| Upsample/Pool |                 2–5 %    | memory-bound            |
| MatMul (v11 C2PSA only) | 2–4 %        | compute-bound (small d) |
| Slice/View    |                 1–3 %    | bandwidth-only          |

The non-Conv buckets together routinely account for **30–45 % of latency**
on a YOLO-S. This is the single most important first-step finding, because
it contradicts the FLOPs-centric mental model that drives most architecture
search work.

---

## 1. Why does Conv dominate FLOPs but not always latency?

**Roofline model — Williams, Waterman, Patterson, *Communications of the ACM* 2009.**
Each kernel sits somewhere on the (arithmetic intensity, throughput) plane.
A kernel is *compute-bound* if its arithmetic intensity (FLOPs / byte moved)
exceeds the GPU's *ridge point* — peak FLOPS divided by peak HBM bandwidth.
For an RTX 3090: peak ≈ 35 TFLOPS FP32, ≈ 936 GB/s → ridge ≈ **37 FLOPs/byte**.

A standard 3×3 conv on a (B=1, Cin=256, Cout=256, H=W=40) tile has AI ≈ 100
FLOPs/byte → compute-bound, near peak. A SiLU on the same tensor has AI =
**~2 FLOPs/byte** (read x, write σ(x)·x) → bandwidth-bound, ~50× below
peak FLOPS but at peak bandwidth. That is exactly why SiLU shows up at
8–15 % of wall time despite being <1 % of FLOPs.

**Implication for v9 → v10 → v11 design:** any new block whose FLOPs are
already small (depthwise, 1×1 expansion, attention with d≤64) lives on
the memory-bound side of the ridge. Reducing its FLOPs further is
pointless; reducing its tensor I/O is everything.

---

## 2. Depthwise / grouped conv: why CSP-style blocks pay a memory tax

**Ma, Zhang, Zheng, Sun — *ShuffleNet V2: Practical Guidelines for Efficient
CNN Architecture Design*, ECCV 2018.** G1 of their guidelines: equal
channel widths minimise *MAC* (memory access cost), not FLOPs. A 1×1 conv
of (C_in × C_out × HW) costs `HW(C_in + C_out) + C_in·C_out` bytes of
DRAM traffic; for fixed FLOPs the MAC is minimised when C_in = C_out.

YOLOv8's **C2f** block aggressively splits-and-concats feature maps along
the channel dim (more gradient paths than YOLOv5's C3). FLOPs are
comparable but **MAC is higher** — visible in your profile as a larger
Concat + Slice/View share and a slightly higher BN share than v5.
YOLOv11 partially walks this back via **C3k2** (closer to v5's C3 with
smaller kernels) — expect a small drop in the Concat bucket vs v8.

---

## 3. SiLU vs ReLU vs Mish: the activation cost trap

**Ramachandran, Zoph, Le — *Searching for Activation Functions*, 2017** (the
Swish/SiLU paper). SiLU = x·σ(x); the gradient is smoother than ReLU's and
the accuracy gain on ImageNet is ~0.6 %. The forward kernel is
`mul(x, sigmoid(x))` — at least two passes through the activation tensor
unless fused.

For inference the cost ranking is roughly:
  ReLU < HardSwish < SiLU < Mish (tanh(softplus(x)) — two transcendentals).

Why this matters at this profiling stage: SiLU's 8–15 % share is **not the
SiLU formula** — it's the *unfused* memory traffic. The same SiLU after
TensorRT's conv-BN-activation fusion drops to ~0 % because the activation
is computed in the conv kernel's epilogue, in registers, never touching
DRAM. Track the SiLU bucket in fp32 vs the equivalent kernel time in the
int8r benchmark — that delta is your fusion win.

---

## 4. BatchNorm: free at training time, not at inference

**Ioffe & Szegedy 2015.** At inference BN collapses to a per-channel
affine: `y = γ̂·x + β̂`. By itself this is bandwidth-bound and dirt cheap.
Why does it still show up at 4–8 %? Because **without** Conv-BN fusion the
BN reads the conv output from DRAM and writes back. With fusion (folding γ̂
into the conv's weight and β̂ into the bias) the BN bucket should vanish.

`torch.ao.quantization` does this fusion *automatically* during
`convert_fx` for `Conv2d-BatchNorm2d-(ReLU/Identity)` triples — but **not**
for `Conv2d-BatchNorm2d-SiLU` in older PyTorch. TensorRT does it always.
This is one of the strongest arguments for the TRT path in your recap.

---

## 5. Add (residual): why CSPNet and ELAN trade compute for memory

**Wang, Liao et al. — *CSPNet: A New Backbone that can Enhance Learning
Capability of CNN*, CVPR-W 2019** (the basis of YOLOv4/v5).
**Wang, Yeh, Liao — *YOLOv9: Learning What You Want to Learn Using
Programmable Gradient Information*, 2024.** GELAN is an ELAN-style block
designed for richer gradient flow; the cost on the inference side is more
element-wise Adds.

Each residual/skip Add reads two tensors and writes one — 3× the bytes per
FLOP of the conv that produced them. In your profile, the Add bucket is a
direct proxy for "how many skip connections this architecture has past the
backbone stem". Compare:

  v5 (C3 with one Add per bottleneck)  <  v8 (C2f, n splits)  ≲  v9 (GELAN)

If the Add bucket on v9s is materially larger than on v5s while their
GFLOPs are similar, that is the *PGI tax* on your hardware — it is real
gradient quality at training time but pure memory traffic at deployment.

---

## 6. Detect head & NMS: why v10 removes it

**Wang et al. — *YOLOv10: Real-Time End-to-End Object Detection*, 2024.**
Section 3.1 introduces *consistent dual assignments* so the model can be
trained with one-to-many heads but inferred with a one-to-one head — no
NMS at deployment.

In your profile NMS will not show up under `profile_ops.py` because it
runs *after* the model forward. It will show up in `benchmark.py` as the
gap between the bare-forward median ms and the end-to-end ms. Numbers we
typically see on bs=1, 640×640, ~300 boxes:

  v5/v8/v9/v11: NMS ≈ 0.6–1.2 ms  (CPU torchvision.ops.nms)
  v10:          NMS ≈ 0 ms (architectural)

For high-speed deployment this matters enormously at small image sizes
where NMS becomes 20–30 % of total latency. Cite this when justifying
the v10 / v11 comparison in your final report.

---

## 7. Why the C2PSA matmul shows up in v11 only

**Ultralytics YOLOv11 release notes (Oct 2024).** v11 introduces
**C2PSA** (Cross-Stage Partial with Spatial-channel Pyramid Attention) in
the neck. The attention is a small MHSA with d_head ≤ 64; per the
roofline at d=64, AI ≈ d → on the memory-bound side. **Dao et al.
2022 — *FlashAttention*** would help here but isn't currently used by
the default Ultralytics implementation — flag this as an optimisation
opportunity for your "optimal architecture" step.

---

## 8. PTQ INT8 — what the two paths buy you and where they differ

**Jacob et al. — *Quantization and Training of Neural Networks for Efficient
Integer-Arithmetic-Only Inference*, CVPR 2018.** The foundational paper.
Weights → int8 symmetric, activations → uint8 asymmetric, biases → int32.
4× weight memory reduction, ~2–4× faster on Tensor-Core-equipped GPUs.

**Krishnamoorthi — *Quantizing deep convolutional networks for efficient
inference: A whitepaper*, 2018.** Per-channel weight quantization is the
single biggest accuracy win over per-tensor (sec 3.3); always use it.

**Wu, Judd, Zhang, Isaev, Micikevicius — *Integer Quantization for Deep
Learning Inference: Principles and Empirical Evaluation*, NVIDIA 2020.**
Empirical table 4: symmetric per-channel weights + asymmetric per-tensor
activations is the configuration that wins on detection backbones —
matches the qconfig in `ptq_torch_ao.py`.

**Migacz — *8-bit Inference with TensorRT*, GTC 2017.** TRT's
EntropyCalibrator2 minimises KL divergence between FP32 and INT8
activation histograms — the calibrator used in `ptq_tensorrt.py`.

**Differences that show up in your recap table:**

| aspect              | torch.ao FX                    | TensorRT                          |
|---------------------|--------------------------------|-----------------------------------|
| Conv-BN-SiLU fusion | partial (Conv-BN only in ≤2.3) | full                              |
| Mixed precision     | manual (skip SKIP_MODULES)     | automatic per-layer FP16 fallback |
| Kernel selection    | reference impls (fbgemm/qnnpack) | autotuned (Myelin)              |
| Tensor Core path    | rare on GPU                    | DP4A (sm_61), IMMA (sm_75+)       |
| Expected speed-up   | 1.2–1.8× vs FP32 on GPU        | 2.5–4× vs FP32 on Ampere+         |
| Expected mAP drop   | 0.3–1.5 mAP                    | 0.2–1.0 mAP (calibrator-dependent)|

If torch.ao's INT8 is *slower* than FP32 on your GPU, that is **expected**
behaviour: PyTorch's INT8 path is CPU-optimised. The fair comparison for
GPU deployment is FP32 → TRT-INT8. The torch.ao number is in the recap
mostly to demonstrate the fusion gap.

---

## 9. From this profile to "the optimal architecture"

The empirical step gives you four ranked levers for the next phase:

1. **Cut activation/skip memory traffic** — biggest gain past 1×1 convs.
   Candidates: replace SiLU with HardSwish (Howard et al. *Searching for
   MobileNetV3*, ICCV 2019); reduce CSP splits; fuse residuals into the
   preceding conv via re-parameterisation (Ding et al. *RepVGG*, CVPR
   2021; Vasu et al. *MobileOne*, CVPR 2023).
2. **Force Conv-BN-Act fusion at deployment** — only TRT or a custom
   ONNX-Runtime fusion pass will give you this for SiLU; otherwise switch
   activation.
3. **Remove NMS** — adopt v10's one-to-one head if your latency target
   is sub-3-ms at the model level.
4. **Quantize aggressively** — int8 weights everywhere, int8 acts
   everywhere except the DFL softmax and the final detect logits, which
   should stay fp16.

The next step is to implement one variant per lever, re-run
`profile_ops.py` + `benchmark.py`, and let the recap table decide.

---

## References

- Williams, Waterman, Patterson. *Roofline: An Insightful Visual Performance Model.* CACM 52(4), 2009.
- Ma, Zhang, Zheng, Sun. *ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design.* ECCV 2018.
- Ramachandran, Zoph, Le. *Searching for Activation Functions.* arXiv:1710.05941, 2017.
- Ioffe, Szegedy. *Batch Normalization.* ICML 2015.
- Wang, Liao et al. *CSPNet.* CVPR-W 2019.
- Wang, Bochkovskiy, Liao. *YOLOv7.* CVPR 2023. (ELAN block.)
- Wang, Yeh, Liao. *YOLOv9: Learning What You Want to Learn Using Programmable Gradient Information.* arXiv:2402.13616, 2024.
- Wang et al. *YOLOv10: Real-Time End-to-End Object Detection.* arXiv:2405.14458, 2024.
- Ultralytics. *YOLO11 release notes.* Oct 2024.
- Howard, Sandler et al. *Searching for MobileNetV3.* ICCV 2019.
- Ding, Zhang, Ma, Han, Ding, Sun. *RepVGG: Making VGG-style ConvNets Great Again.* CVPR 2021.
- Vasu, Gabriel, Zhu, Tuzel, Ranjan. *MobileOne: An Improved One millisecond Mobile Backbone.* CVPR 2023.
- Dao, Fu, Ermon, Rudra, Ré. *FlashAttention.* NeurIPS 2022.
- Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018.
- Krishnamoorthi. *Quantizing deep convolutional networks for efficient inference: A whitepaper.* arXiv:1806.08342, 2018.
- Wu, Judd, Zhang, Isaev, Micikevicius. *Integer Quantization for Deep Learning Inference.* arXiv:2004.09602, 2020.
- Migacz. *8-bit Inference with TensorRT.* GTC 2017.
