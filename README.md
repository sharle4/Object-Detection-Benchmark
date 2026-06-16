# YOLO-s family — production TensorRT inference pipeline

Full TensorRT graph optimization for **YOLOv5s / v6s / v8s / v9s / v10s / v11s**,
batch = 1, NVIDIA T4 / Ampere. Replaces the manual Conv-BN-fold + autocast
"Tensor-Core islands" study with a real deployment stack while keeping the
measurement protocol identical (warmup 50 / 1000 timed iters, CUDA events,
COCO val2017 2000-image subset, seed 42) so results are directly comparable.

```
yolo_trt/
├── config.py        locked protocol + per-model specs
├── model_graph.py   optimize_model_graph(): fold / reparam / strip / verify
├── onnx_export.py   export_to_onnx(): simplify + EfficientNMS_TRT splice
├── trt_build.py     build_tensorrt_engine(): FP16/INT8, caches, profiles
├── preprocess.py    letterbox into pinned memory (+ zero-copy hook)
├── trt_runtime.py   allocate_buffers(), TRTRunner (CUDA Graph), multi-stream
├── benchmark.py     benchmark_engine(): p50/p99/std/FPS/util/mem/load-time
├── validate.py      validate_accuracy(): in-engine COCO mAP + ≤0.3 % guard
└── run_all.py       orchestrator for all six models
```

Quick start:

```bash
pip install -r requirements.txt
python -m yolo_trt.run_all --models yolov8s --map        # FP16 + CUDA Graph
python -m yolo_trt.run_all --int8                        # adds INT8 variant
```

---

## Why each optimization improves latency

The FP32 study established that the baselines were **60–82 % host-bound**:
p99 tails of 0.4–0.6 s were dispatch jitter, not compute. The pipeline below
attacks, in priority order: (1) kernel fusion, (2) host-overhead elimination,
(3) engine-level optimization, (4) memory, (5) precision, (6) tail latency.

### 1 · Kernel fusion (graph prep + TRT lowering)

| Step | Where | Effect |
|---|---|---|
| Conv+BN static fold | `model_graph.py` | One kernel instead of two per layer; verified numerically lossless. Pre-folding also lets TRT's **Conv+BN+SiLU single-kernel fusion** pattern fire on every brick (C3, C2f, RepNCSPELAN4, C2PSA internals). |
| Reparameterization | `model_graph.py` | YOLOv6 RepConv backbone and YOLOv9 GELAN/RepNCSPELAN multi-branch blocks collapse to single 3×3 convs (`fuse_convs`/`switch_to_deploy`). This is exactly the headroom the report flagged for v9s (projected 1.91× vs measured 1.13×): the neck's parallel branches become fusable straight-line convs. |
| Training-branch removal | `model_graph.py` | Dropout/DropPath → Identity; heads flipped to export mode so decode (DFL, grid add, stride mul) traces as **static tensor ops** — no Python control flow survives into ONNX. |
| ONNX simplification | `onnx_export.py` | onnx-simplifier + Polygraphy constant-fold collapse the decode arithmetic (anchor grids, strides become initializers), shrinking node count so TRT's pattern matchers see clean Conv→Act→Conv chains. |
| C2PSA (v11) | TRT lowering | Attention is left as MatMul/Softmax/MatMul; TRT 10 lowers this to fused multi-head-attention-style kernels on its own — manual rewriting would block the fusion. |
| In-engine NMS | `onnx_export.py` | `EfficientNMS_TRT` fuses score-filter + class-aware NMS + top-K into **one plugin kernel inside the engine**. v10s keeps its NMS-free head (already (1, 300, 6)). |

### 2 · Host-overhead elimination (the tail killer)

* **Single static engine** replaces ~200–400 PyTorch op dispatches per image
  with one `enqueueV3` call — the terminal form of the report's
  "reduced host dispatch" lever.
* **CUDA Graph capture** (`trt_runtime.py`): after warmup, the whole
  H2D-copy → engine → D2H-copy sequence is captured and replayed as
  **one `cudaGraphLaunch`**. Per-inference CPU cost drops to a single launch
  syscall; this is what turns 70 ms std into ~0 and removes the p99 tail.
* **No Python NMS, no host post-processing**: outputs are fixed-shape
  (num_dets, boxes, scores, classes), so there is **exactly one stream sync
  per image** and zero data-dependent host logic. (The only host work left
  is un-letterboxing ≤ 300 boxes during mAP eval.)
* **Persistent execution context** — created once; no per-call setup.

### 3 · Engine-level optimization (`trt_build.py`)

* `builder_optimization_level = 5` — exhaustive tactic search, paid once.
* **Tactic sources**: JIT + edge-mask convolution tactics enabled (cuBLAS/
  cuDNN kept where the installed TRT still exposes them).
* **Timing cache persisted** (`artifacts/caches/trt_timing.cache`) — rebuilds
  reuse measured tactics: deterministic kernel selection and second-scale
  rebuilds.
* **Engine cache** — `.engine` + ONNX fingerprint; process start is a
  ~0.1 s deserialize instead of a build (`engine_load_s` is reported).
* **Explicit batch + static shapes** for the latency engine (min=opt=max =
  1×3×640×640) so TRT picks shape-specialized kernels; an optional
  **dynamic profile** (1/1/8) is available for batch-elastic serving.
* **Workspace 8 GB** — never reject a faster tactic for scratch memory.
* **Strongly-typed mode** available as a flag (TRT ≥ 10) for graphs that
  carry their own precision.

### 4 · Memory optimization (`trt_runtime.py`)

* **Pinned (page-locked) host buffers** — `cudaMemcpyAsync` DMAs directly;
  pageable memory would force a hidden staging copy *and* serialize the copy.
* **Preallocated device buffers**, `set_tensor_address` once — stable
  addresses (also a CUDA-Graph requirement), zero per-call allocation.
* **Async H2D/D2H on one stream**, copies overlapped with the enqueue.
* **Zero-copy hook**: `TRTRunner.input_device_ptr` — a DALI / CV-CUDA /
  NVJPEG preprocessor that writes the device buffer directly skips the H2D
  copy entirely; `letterbox_into()` already writes the pinned buffer with no
  intermediate host copies.
* **Multi-stream**: `MultiStreamRunner` shares one engine's weights across N
  contexts/streams to overlap copy(k+1) with compute(k) for multi-feed use.

### 5 · Precision optimization

* **FP16 builder flag** — instead of the study's hand-picked per-brick
  "FP16 islands", TRT times FP16 *and* FP32 tactics **per layer** and keeps
  the winner. The v5s C3 regressions the report measured (under-filled
  Tensor-Core tiles at bs = 1) are avoided automatically because the slower
  FP16 tactic simply loses the timing race.
* **Per-layer FP32 fallback** — if FP16 mAP drops > 0.3 % vs the FP32-engine
  reference, the engine is rebuilt with `OBEY_PRECISION_CONSTRAINTS` forcing
  pattern-matched layers (NMS/Sigmoid/Softmax) to FP32 and re-validated.
* **INT8 (optional)** — entropy calibration on the COCO subset with a
  persisted calibration cache; FP16 fallback stays enabled so layers that
  regress in INT8 run FP16.

### 6 · Tail-latency reduction (the headline)

Everything above converges here: one graph launch, one sync, no Python in
the loop, fixed shapes, no allocator churn. `benchmark_engine()` reports
p50 / p99 / std under the locked protocol plus a **pipelined** mode
(back-to-back enqueues, one sync) that shows the dispatch-free steady state.

---

## Per-model notes

| Model | Architecture-aware handling |
|---|---|
| v5s | C3 chains fold to Conv+SiLU sequences TRT fuses; Detect decode constant-folded; FP16 left to per-layer tactic timing (avoids the measured C3 FP16 regressions). |
| v6s | EfficientRep backbone reparameterized (RepConv → deploy 3×3); FP16 backbone is where the report measured 2.13× — TRT keeps it. Random-init YAML ⇒ latency-only, mAP NA. |
| v8s | C2f folds cleanly; head flattened by export-mode trace + simplifier; little structural headroom (as measured) ⇒ gains come from dispatch removal. |
| v9s | GELAN / RepNCSPELAN **deep-fused** (reparam + fold + TRT FP16 on neck convs) — exactly the "reparam fusion + FP16 on neck convs" the report named as the remaining 1.91×-vs-1.13× gap. |
| v10s | NMS-free head kept end-to-end: engine emits (1, 300, 6) directly; v10Detect top-k traced statically; no plugin needed. |
| v11s | C2PSA partial self-attention lowered to TRT-fused MatMul/Softmax kernels; everything else folds like v8. |

## Benchmark fields

`p50_ms · mean_ms · p99_ms · std_ms · fps · pipelined_ms_per_img ·
gpu_util_pct · gpu_mem_mb · engine_load_s · mAP_subset2000` — written to
`results/trt_results.csv` for variants `trt_fp16`, `trt_fp16_graph`, and
(optionally) `trt_int8_graph`.
