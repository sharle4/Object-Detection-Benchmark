# YOLO-family inference optimization (S3 phase)

This tree takes the six FP32 baseline detectors (`models/yolo/<model>/`) and
applies a sequence of **inference-only** optimizations, measuring latency / FPS /
mAP after each stage. Every optimization is explained at the *elementary brick*
level: which op is modified, which CUDA kernel is affected, and which library
does the work — because the point of S3 is to *understand and justify* each
speedup, not just to report a faster number.

Nothing here changes model weights' meaning: outputs stay numerically equivalent
to the FP32 baseline (mAP is re-measured once per model to confirm).

---

## What each optimization does

### Conv + BatchNorm fusion (`shared/conv_bn_fusion.py`)
The trained block `Conv2d -> BatchNorm2d -> activation` has, at inference time, a
BatchNorm that is just a *fixed* per-channel affine map (it uses the frozen
running mean/var, not batch stats). Two consecutive linear ops can be collapsed
into one. The fold absorbs BN's `gamma, beta, mean, var` into the conv's weight
and bias:

```
scale_c   = gamma_c / sqrt(var_c + eps)
W_fused_c = scale_c * W_c
b_fused_c = scale_c * (b_c - mean_c) + beta_c
```

**Elementary brick changed:** the `cudnn_batch_norm` kernel (the #2 kernel in
every YOLOX / DAMO-YOLO profile) is *eliminated*; `cudnn_convolution` keeps the
same FLOPs but now carries the folded weights. One fewer kernel launch and one
fewer full feature-map read/write per block. Library:
`torch.nn.utils.fusion.fuse_conv_bn_eval` (we only locate the pairs; PyTorch does
the algebra).

### AMP FP16 (`shared/amp_wrapper.py`)
`torch.autocast("cuda", float16)` leaves the stored weights in FP32 but runs
*eligible* ops in FP16 for the duration of the forward pass. On the T4 (Turing,
compute 7.5) the FP16 path of a convolution / matmul dispatches to the **Tensor
Cores**, which do 4×4 FP16 multiply-accumulate per instruction — ~2-3× the FP32
throughput on the compute-bound conv kernels that dominate these models.

**Elementary brick changed:** `cudnn_convolution` is dispatched to its FP16
Tensor-Core variant. Autocast keeps reductions (BatchNorm, softmax, layernorm) in
FP32 for numerical stability, which is why detection mAP is essentially
unchanged. The wrapper takes an FP32 input and returns FP32 outputs (tensors are
cast back with `.float()`), so every downstream NMS / de-letterbox adapter sees
the same dtypes as the baseline. Library: `torch.autocast`.

### CUDA Graphs (`shared/cuda_graph_wrapper.py`)
At batch=1 a forward pass launches *many* tiny kernels, each a separate CPU→driver
call. When kernels are small (exactly the batch=1 regime) the CPU cannot enqueue
work fast enough and the GPU idles between kernels — this is the "CPU launch
overhead" the profiler measured at ~22% for YOLOX-m and ~33% for DAMO-YOLO. A
`torch.cuda.CUDAGraph` records the entire launch sequence once; `graph.replay()`
re-issues *all* kernels with a single CPU call.

**Elementary brick changed:** the per-kernel launch path. The same kernels run in
the same order — only the submission mechanism changes, collapsing hundreds of
launches into one replay. Requires a fully static graph (fixed input shape, no
data-dependent control flow); capture is guarded with a clear error. Library:
`torch.cuda.CUDAGraph`.

### torch.compile / TorchInductor (used in `yolov7`, `yolov7x`, `damo_yolo_m`)
`torch.compile(backend="inductor")` traces the forward into an FX graph and
codegens fused **Triton** kernels. Chains of adjacent elementwise ops (SiLU,
`add_`, `concat`, `slice`) that would otherwise each launch a kernel and round-trip
the feature map through global memory are fused into single kernels.

**Elementary brick changed:** the elementwise "glue" between convs — fewer kernel
launches and fewer memory round-trips of the activation tensors. It also schedules
launches ahead of time, which tends to shrink run-to-run variance (relevant for
YOLOv7-X's larger std and DAMO-YOLO's heterogeneous NAS graph). Set
`TORCH_COMPILE_DEBUG=1` to dump the exact fusion list (`output_code.py`). Library:
`torch.compile`.

---

## Per-model optimization map

| Model        | Conv+BN fusion | AMP FP16 | CUDA Graphs | torch.compile |
|--------------|:--------------:|:--------:|:-----------:|:-------------:|
| `yolox_m`    | ✅             | ✅       | ✅          | —             |
| `yolox_l`    | ✅             | ✅       | —           | —             |
| `yolox_x`    | ✅             | ✅       | —           | —             |
| `yolov7`     | already at load¹| ✅      | —           | ✅            |
| `yolov7x`    | already at load¹| ✅      | —           | ✅            |
| `damo_yolo_m`| ✅ (stage 2)   | ✅ (stage 3) | —       | ✅ (stage 1)  |

¹ YOLOv7 / YOLOv7-X are loaded with `model.fuse()` already applied, which does
**both** RepConv reparameterization *and* the Conv+BN fold. There is no BatchNorm
left to fuse and we must not re-fuse — so they get no separate Conv+BN stage.

**Why CUDA Graphs only on YOLOX-m:** the relative win scales with the launch-
overhead fraction. YOLOX-m (~22%) has the most to gain; YOLOX-l (~8.6%) and
YOLOX-x (~3.1%) are increasingly compute-bound, so graphs would give diminishing
returns. DAMO-YOLO's launch overhead is high (~33%) but its heterogeneous NAS
graph is better addressed by `torch.compile` (which also handles the variance).

**Why compile is stage 1 for DAMO-YOLO:** its 32.9% CPU overhead + std≈5.30 ms
point to a launch/scheduling problem first; a static compiled graph is the
highest-priority fix before any precision change.

---

## How to run

From the repo root, in a Colab session that has already run the setup notebooks
(so `utils/loop_bench.py`, `utils/coco_loader.py`, `utils/coco_eval.py` exist and
the COCO val2017 subset is on Drive):

```bash
# one model, all stages -> results/yolo/optimized/<model>.json
python -m optim.yolo.yolox_m.optimize

# all six models -> per-model JSONs + results/yolo/optimized/optimization_summary.csv
python -m optim.yolo.run_all_optimizations
```

Each shared utility is also runnable standalone for a quick sanity check:

```bash
python -m optim.yolo.shared.conv_bn_fusion      # counts + folds pairs on yolox_m, checks output shape
python -m optim.yolo.shared.amp_wrapper         # bare vs AMP speedup on yolox_m
python -m optim.yolo.shared.cuda_graph_wrapper  # bare vs graph speedup on yolox_m
```

Dependencies: none beyond the existing `requirements-yolo.txt` — see
`requirements-optim-yolo.txt`.

---

## Results table template (professor's required format)

Fill one row per (model, stage). `Backend` = eager / inductor / cudagraph;
`Optimization` = the stage name; `Latency` is mean ms (batch=1, T4).

| Model       | Backend   | Precision | Optimization     | Latency (ms) | FPS  | mAP   | Notes |
|-------------|-----------|-----------|------------------|-------------:|-----:|------:|-------|
| yolox_m     | eager     | FP32      | baseline         |        21.80 | 45.9 | —     | reference |
| yolox_m     | eager     | FP32      | conv_bn_fusion   |              |      | —     | BN kernel removed |
| yolox_m     | eager     | FP16      | amp_fp16         |              |      | —     | Tensor Cores |
| yolox_m     | cudagraph | FP16      | cuda_graphs      |              |      | x.xx  | launch overhead removed |
| yolox_l     | eager     | FP32      | baseline         |        41.80 | 23.9 | —     | reference |
| ...         |           |           |                  |              |      |       | |

`results/yolo/optimized/optimization_summary.csv` is exactly this table in CSV
form (columns: `model, stage, opt_applied, elementary_op_changed, mean_ms, fps,
mAP, speedup_vs_baseline`), ready to paste/plot.

---

## Output schema (`results/yolo/optimized/<model>.json`)

```json
{
  "model": "yolox_m",
  "gpu": "Tesla T4",
  "device": "cuda:0",
  "n_iters": 1000,
  "optimizations": [
    {"stage": "baseline",       "opt_applied": "none", "elementary_op_changed": "none",
     "mean_ms": 21.8, "std_ms": 0.70, "fps": 45.9, "mAP": "not_measured ..."},
    {"stage": "conv_bn_fusion", "opt_applied": "fuse_conv_bn_eval",
     "elementary_op_changed": "cudnn_batch_norm eliminated; cudnn_convolution weights absorbed BN params",
     "n_pairs_fused": 78, "mean_ms": ..., "fps": ..., "mAP": "not_measured"},
    {"stage": "amp_fp16",   "opt_applied": "torch.autocast(cuda, float16)", "...": "..."},
    {"stage": "cuda_graphs","opt_applied": "torch.cuda.CUDAGraph", "mAP": 0.xx, "...": "..."}
  ],
  "mAP_baseline": 0.xx, "mAP_optimized": 0.xx, "mAP_delta": ...,
  "mAP_warning": "(present only if mAP dropped > 0.5 points)"
}
```

mAP is measured **once**, on the fully optimized model. The `mAP_delta` is
computed against the FP32 baseline mAP read from `results/yolo/<model>.json` *if
that file is present* (it is a gitignored runtime artifact); otherwise the delta
is reported as unavailable.

---

## Limitations and known issues

- **Colab-only execution.** The scripts import `utils.loop_bench` /
  `utils.coco_eval`, which are generated by the `%%writefile` cells in
  `utils/notebooks/01_*` and `03_*` at Colab runtime, and they need a CUDA GPU +
  the COCO val2017 subset on Drive. They cannot run on a plain checkout.
- **mAP needs Drive.** `evaluate_map`'s default annotation path is
  `/content/drive/MyDrive/dsai_coco/annotations/instances_val2017.json`. The mAP
  step is wrapped in try/except so a missing dataset logs an error into the JSON
  instead of aborting the run; latency results are still written.
- **CUDA Graphs are static.** Capture assumes a fixed (1, 3, 640, 640) input and
  no data-dependent control flow. If a model cannot be captured, the wrapper
  raises a clear message and the per-model script falls back to the AMP model as
  final (so the final stage is never slower than baseline).
- **torch.compile on DAMO-YOLO may fall back.** The MAE-NAS (TinyNASL35) backbone
  + GFL head can carry dynamic shapes / control flow TorchInductor cannot trace.
  Compile failure is caught, `compile_fallback_reason` is logged in the JSON, and
  the pipeline continues with the eager model — never aborts (spec Constraint 7).
- **First compiled call is slow.** `torch.compile`'s one-time compilation happens
  during the 50 warmup iters of `benchmark_inference`, so it does not pollute the
  timed window — but the warmup itself takes noticeably longer for compiled models.
- **AMP precision.** FP16 AMP keeps reductions in FP32, so mAP is expected within
  noise of the baseline; any drop > 0.5 mAP points is surfaced as `mAP_warning`.
- **Frozen files.** `load.py`, `bench.py`, `_yolo_coco_dataset.py`,
  `utils/loop_bench.py`, `utils/coco_eval.py` are never modified. The per-model
  post-processing adapters are *imported* from each `bench.py`, not duplicated.
