# Methodology — Micro-Benchmarking & Profiling Protocol

This document provides a rigorous, academic description of the measurement methodology used in this benchmarking suite. It is intended for reproducibility and peer review.

---

## Table of Contents

1. [Timing Methodology: Why `torch.cuda.Event`](#1-timing-methodology-why-torchcudaevent)
2. [Warmup Protocol](#2-warmup-protocol)
3. [Hook Injection Strategy](#3-hook-injection-strategy)
4. [Sub-Module Decomposition](#4-sub-module-decomposition)
5. [Statistical Protocol](#5-statistical-protocol)
6. [Model Weight Selection](#6-model-weight-selection)
7. [Representative Image Selection](#7-representative-image-selection)
8. [Known Limitations](#8-known-limitations)

---

## 1. Timing Methodology: Why `torch.cuda.Event`

### The Problem with CPU-Side Timers

CUDA operations are **asynchronous by design**. When the CPU calls a CUDA operation (e.g., a convolution), it does not wait for the GPU to finish — it merely enqueues the operation onto the GPU command queue and returns immediately. This means:

```python
# INCORRECT — measures CPU submission time, NOT GPU execution time
start = time.time()
output = model(image)       # Returns instantly (work is queued, not done)
end = time.time()           # This timestamp is BEFORE the GPU finishes
latency = end - start       # Under-estimates true latency
```

Even `time.perf_counter()` suffers from this problem. Adding `torch.cuda.synchronize()` around `time.time()` would block the CPU until the GPU finishes, but the measured time would still include CPU-to-GPU launch overhead, OS scheduling jitter, and Python interpreter overhead — not the pure GPU execution time.

### The Solution: GPU-Side Timestamps

`torch.cuda.Event(enable_timing=True)` records timestamps **directly on the GPU clock**:

```python
start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)

start_event.record()         # Records GPU timestamp when this point in the
                              # command queue is reached
output = model(image)        # Enqueues GPU work
end_event.record()           # Records GPU timestamp when all preceding work completes

torch.cuda.synchronize()     # Blocks CPU until end_event is processed
latency = start_event.elapsed_time(end_event)  # True GPU-side duration (ms)
```

Key properties of CUDA Events:
- **GPU-side timestamps**: Measured by the GPU's internal clock, immune to CPU scheduling noise.
- **Negligible overhead**: Event recording adds ~0.5 μs per event — unmeasurable at the millisecond scale of inference.
- **Microsecond precision**: CUDA Events have ~0.5 μs resolution on modern GPUs.
- **No pipeline stalls**: Unlike `cudaDeviceSynchronize()` called in a loop, events don't force a full pipeline flush between iterations — they record timestamps as the command stream flows.

### Why `synchronize()` After Each Iteration?

Without synchronization, the CPU would race ahead, recording events for future iterations before the GPU finishes current ones. `start.elapsed_time(end)` requires both events to be processed on the GPU, so `synchronize()` ensures correctness. The synchronization cost (~1-5 μs) is negligible compared to inference latency (~20-80 ms).

---

## 2. Warmup Protocol

We run **50 warmup iterations** before any timing. This is necessary because:

### 2.1 CUDA Context Initialization
The first CUDA operation on a device triggers lazy initialization of the CUDA driver context, which involves:
- Allocating GPU memory for the context (~100-300 MB)
- Loading cuDNN and cuBLAS libraries
- Initializing the CUDA memory allocator

This one-time cost is 200-500 ms and would corrupt timing of early iterations.

### 2.2 JIT Compilation and Autotuning
PyTorch and cuDNN may compile or select optimal kernel implementations on first invocation:
- **cuDNN autotuning**: Tests multiple convolution algorithms and caches the fastest one. Different input shapes trigger different algorithm searches.
- **CUDA JIT**: Some operations compile PTX to SASS on first launch.
- **PyTorch lazy compilation**: `torch.compile` (if used) triggers compilation on first call.

### 2.3 Memory Allocator Warmup
PyTorch's caching CUDA memory allocator (`CUDACachingAllocator`) starts with an empty pool. Early iterations trigger `cudaMalloc` system calls, which are 10-100× slower than cached allocations. After warmup, the allocator has a stable pool and serves all requests from cache.

### 2.4 GPU Clock Stabilization
The NVIDIA T4 GPU uses dynamic clock scaling (GPU Boost). Starting from idle:
- The GPU may be in a low-power state (P8) at ~300 MHz
- First computations trigger a ramp to the boost clock (~1590 MHz)
- This stabilization takes 5-15 iterations under sustained load

**50 iterations** is sufficient for all four effects to stabilize on a T4.

---

## 3. Hook Injection Strategy

### 3.1 Mechanism

We use PyTorch's `register_forward_pre_hook` and `register_forward_hook` to inject `torch.profiler.record_function` annotations into the model without modifying any source code:

```python
def _make_pre_hook(label: str):
    def hook(module, input):
        module._profiler_ctx = torch.profiler.record_function(label)
        module._profiler_ctx.__enter__()
    return hook

def _post_hook(module, input, output):
    module._profiler_ctx.__exit__(None, None, None)
```

### 3.2 How It Works

1. **Pre-hook** fires before the module's `forward()` method. It creates a `record_function(label)` context manager and enters it (calls `__enter__`).
2. The module's `forward()` executes normally, with all CUDA operations annotated under the label.
3. **Post-hook** fires after `forward()` returns. It exits the context manager (calls `__exit__`), closing the labeled region.

### 3.3 Why This Approach?

| Alternative | Problem |
|-------------|---------|
| Manual decomposition (`model.backbone(x)`, `model.rpn(x, ...)`) | Requires replicating torchvision's internal data flow (image transforms, target handling, loss computation). Fragile across versions. |
| Monkey-patching `forward()` | Modifies model code, risk of subtle bugs in tensor lifecycle. |
| `torch.profiler` alone (without `record_function`) | Only reports per-operator times (e.g., `aten::conv2d`), not per-component times (e.g., "Backbone" vs "RPN"). |
| External profilers (nsys, ncu) | No sub-module labeling — only see kernel-level detail. |

Hooks are **non-invasive**, **version-agnostic** (work with any `GeneralizedRCNN`), and **removable** (via `handle.remove()`).

### 3.4 Hook Overhead

Each hook invocation adds ~1-3 μs of Python overhead (function call + `record_function` context manager). With ~5 hooks per inference and ~50 ms inference time, this is **0.01-0.03%** overhead — negligible.

**Important**: During the CUDA Event timing pass, the sub-module hooks are active but their overhead is negligible. The backbone operation hooks (which attach to every Conv2d, BatchNorm, ReLU) are only active during the torch.profiler pass to avoid any timing contamination.

---

## 4. Sub-Module Decomposition

All three models inherit from `torchvision.models.detection.GeneralizedRCNN`, which processes images through a fixed pipeline:

```
Input Image
    ↓
┌──────────────────────────┐
│  GeneralizedRCNNTransform │  Resize + Normalize (CPU/GPU)
└──────────────────────────┘
    ↓
┌──────────────────────────┐
│  Backbone.body            │  ResNet-50 or ResNet-101 feature extraction
│  (label: "Backbone")      │  Output: multi-scale feature maps {C2..C5}
└──────────────────────────┘
    ↓
┌──────────────────────────┐
│  Backbone.fpn             │  Feature Pyramid Network
│  (label: "FPN")           │  Output: multi-scale feature maps {P2..P5, P6}
└──────────────────────────┘
    ↓
┌──────────────────────────┐
│  RPN                      │  Region Proposal Network
│  (label: "RPN")           │  Output: ~1000 proposals (boxes + objectness)
└──────────────────────────┘
    ↓
┌──────────────────────────┐
│  RoI Heads                │  Box classification + regression
│  (label: "RoI-Heads")     │  Output: refined boxes + class scores
│                           │  Includes RoIAlign + NMS
└──────────────────────────┘
    ↓ (Mask R-CNN only)
┌──────────────────────────┐
│  Mask Head + Predictor    │  Mask feature extraction + prediction
│  (labels: "Mask-Head",    │  Output: per-instance binary masks
│   "Mask-Predictor")       │
└──────────────────────────┘
    ↓
Detections
```

### 4.1 Backbone Operation Breakdown

Within the backbone (ResNet-50 or ResNet-101), we further classify operations:

| Operation | Module Type | Expected % (ResNet-50) |
|-----------|-------------|----------------------|
| Convolution | `nn.Conv2d` | ~80-85% |
| Batch Normalization | `nn.BatchNorm2d` | ~10-12% |
| Activation | `nn.ReLU` | ~3-5% |

This breakdown is captured via a second set of hooks attached only during the `torch.profiler` pass.

---

## 5. Statistical Protocol

### 5.1 Sample Size
We run **1000 timed iterations** per model. This sample size provides:
- Narrow confidence intervals (95% CI width ≈ ±0.06σ)
- Robustness to rare outliers (thermal throttling, OS interrupts)
- Detection of multi-modal distributions (e.g., cuDNN algorithm switching)

### 5.2 Reported Metrics
- **Mean (μ)**: Average inference latency across all 1000 iterations.
- **Standard Deviation (σ)**: Measures iteration-to-iteration variance, which captures GPU clock fluctuations, OS jitter, and memory allocator behavior.
- **Throughput (FPS)**: Computed as `1000 / mean_ms` — the theoretical maximum FPS at batch size 1.

### 5.3 Outlier Handling
We do **not** remove outliers. In production systems, outliers (P99/P99.9 latency) are critically important. The violin plots in the visualization output reveal the full distribution shape, including any tail behavior.

---

## 6. Model Weight Selection

All three models use **v1 architecture variants** with native COCO-pretrained weights:

| Model | Constructor | Weights |
|-------|------------|---------|
| Faster R-CNN R50 | `fasterrcnn_resnet50_fpn(weights='DEFAULT')` | COCO v1 |
| Faster R-CNN R101 | `fasterrcnn_resnet101_fpn(weights='DEFAULT')` | COCO v1 |
| Mask R-CNN R50 | `maskrcnn_resnet50_fpn(weights='DEFAULT')` | COCO v1 |

### Why Pretrained Weights Matter for Latency

In two-stage detectors, inference latency is **data-dependent**:

1. The RPN generates proposals with confidence scores.
2. Proposals above a threshold are sent to the RoI Heads.
3. The number of proposals directly affects RoI Head compute time.

A randomly initialized RPN produces **uniformly random confidence scores**, causing most proposals to exceed the threshold. This saturates `post_nms_top_n` (default: 1000), forcing the RoI Heads to process the maximum number of proposals. In contrast, a well-trained RPN produces realistic confidence distributions, sending only ~100-300 proposals to the RoI Heads.

**Consequence**: Random weights artificially inflate RoI Head latency by 2-5×, making latency comparisons between models meaningless.

---

## 7. Representative Image Selection

We use **COCO val2017 Image ID 397133** — an urban street scene containing:
- **Multiple object scales**: Pedestrians (small), cars (medium), buildings (large)
- **Dense scene**: 10-20 objects, generating a realistic number of proposals
- **Natural statistics**: Real-world color/texture distributions that BatchNorm layers expect

### Why Not Synthetic Noise?

`torch.randn()` generates pixel values from a standard normal distribution (μ=0, σ=1). This is problematic because:

1. **BatchNorm divergence**: BatchNorm running statistics (learned during training on ImageNet/COCO) assume pixel distributions consistent with natural images. White noise produces wildly different activation statistics, causing numerical instability.
2. **RPN saturation**: Noise produces uniform feature maps, causing the RPN to generate either zero or maximum proposals — neither is representative of real-world behavior.
3. **Non-reproducible artifacts**: The specific random seed would affect the proposal distribution, making benchmarks non-reproducible across different random inputs.

---

## 8. Known Limitations

### 8.1 Hook Overhead
While negligible for sub-module hooks (~5 hooks, ~15 μs total), the backbone operation hooks (~50+ hooks for all Conv2d/BN/ReLU layers) introduce measurable overhead (~2-5%). This is why backbone op hooks are only active during the `torch.profiler` pass, not during CUDA Event timing.

### 8.2 Profiler Overhead
`torch.profiler` adds 5-15% overhead due to trace collection, memory tracking, and Python callbacks. The CUDA Event timing pass runs WITHOUT the profiler to get clean latency numbers. The profiler pass is a separate, qualitative analysis.

### 8.3 Thermal Throttling
The T4 GPU throttles clocks when the junction temperature exceeds ~83°C. During 1000 consecutive inferences, the GPU temperature rises, potentially causing later iterations to be ~5-10% slower than early ones. This manifests as a right-skewed latency distribution.

### 8.4 Colab Variability
Google Colab instances share physical GPUs via MIG or time-slicing. Co-tenant workloads can introduce latency spikes. Running the benchmark multiple times and checking for consistency is recommended.

### 8.5 Single Image Limitation
Using a single representative image means we measure latency for ONE specific input distribution. Different images (more/fewer objects, different scales) will produce different proposal counts and thus different RoI Head latencies. This is a deliberate trade-off: we prioritize measurement precision (low variance from identical inputs) over coverage (measuring across diverse inputs).

### 8.6 Batch Size 1
All measurements are at batch size 1. This is representative of latency-sensitive applications (e.g., autonomous driving, real-time surveillance) but does NOT reflect throughput-optimized scenarios where larger batches amortize kernel launch overhead.

---

## References

1. S. Ren, K. He, R. Girshick, J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," NeurIPS 2015.
2. K. He, G. Gkioxari, P. Dollár, R. Girshick, "Mask R-CNN," ICCV 2017.
3. T.-Y. Lin et al., "Feature Pyramid Networks for Object Detection," CVPR 2017.
4. PyTorch Profiler documentation: https://pytorch.org/docs/stable/profiler.html
5. NVIDIA CUDA Event documentation: https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html
6. NVIDIA T4 Datasheet: https://www.nvidia.com/en-us/data-center/tesla-t4/