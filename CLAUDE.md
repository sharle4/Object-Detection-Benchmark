# CLAUDE.md — ProjectDSAI2026_2 (jesussebastian)

## Project context

Telecom Paris 2A SD project. Benchmark suite for YOLO-family object-detection
models, run in parallel with other student teams (e.g. Antoine → DETR family)
for cross-model comparison. Results must follow a shared protocol so numbers
are directly comparable across teams.

Owner tag: **jesussebastian**
Branch: **jesus_sebastian**
Repo: `gitlab.enst.fr:dsai/projects-2026/ProjectDSAI2026_2`
Runtime: Google Colab T4 GPU (16 GB GDDR6, FP32 eager mode)

---

## Models benchmarked

| Name | Architecture | Checkpoint source |
|---|---|---|
| `yolox_m` | YOLOX-m (YOLOPAFPN + YOLOXHead) | Megvii-BaseDetection/YOLOX 0.1.1rc0 |
| `yolox_l` | YOLOX-l | same |
| `yolox_x` | YOLOX-x | same |
| `damo_yolo_m` | DAMO-YOLO-M (TinyNASL35 + GiraffeNeck + ZeroHead) | HuggingFace Cwhgn/DAMO-YOLO-M |
| `yolov7` | YOLOv7 (flat nn.Sequential, RepConv fused) | WongKinYiu/yolov7 v0.1 |
| `yolov7x` | YOLOv7-X | same |

---

## Benchmark protocol (exact, cross-team comparable)

- **GPU**: NVIDIA Tesla T4, FP32, eager mode (no torch.compile / TensorRT / quantization)
- **Input**: single 640×640 image, index-0 of the seed=42 2000-image COCO val2017 subset,
  preprocessed per-model (YOLOX → BGR [0,255]; YOLOv7 → RGB [0,1]; DAMO → RGB [0,255])
- **Latency**: 50 warmup + 1000 timed `model(x)` calls, each bracketed by
  `torch.cuda.Event(enable_timing=True)` + `torch.cuda.synchronize()`
- **Seeds**: `random.seed(42)`, `np.random.seed(42)`, `torch.manual_seed(42)`,
  `torch.cuda.manual_seed_all(42)` at the top of every `main()`
- **Post-processing**: included in forward pass (YOLO decode is inside `model.eval()`)
- **mAP**: 2000-image seed=42 COCO val2017 subset, via `utils.coco_eval.evaluate_map`

---

## Key files

### Benchmark scripts (committed, protocol-correct)
```
models/yolo/<model>/bench.py     # 6 scripts — latency + mAP, one per model
models/yolo/run_all_baselines.py # runs all 6 sequentially, writes baseline_yolo_family.csv
models/yolo/_yolo_coco_dataset.py # CocoYoloDataset, get_coco_val_subset_yolo(), letterbox
```

### Model loaders
```
models/yolo/<model>/load.py      # load_model() — downloads checkpoint on first run
models/yolo/yolov7/load.py       # patches torch.hub + calls model.fuse() for RepConv
models/yolo/damo_yolo_m/load.py  # clones DAMO-YOLO repo to vendor/ on first run
```

### Utilities
```
utils/loop_bench.py              # benchmark_inference() — the timed harness
utils/coco_loader.py             # CocoSubsetDataset, get_fixed_image() (DETR-style)
utils/coco_eval.py               # evaluate_map()
```

### Optimization scripts (S3 phase — inference-only, all committed)
```
optim/yolo/shared/conv_bn_fusion.py     # fuse_conv_bn() via torch fuse_conv_bn_eval
optim/yolo/shared/amp_wrapper.py        # AMPWrapper — autocast(fp16), FP32 in/out
optim/yolo/shared/cuda_graph_wrapper.py # CUDAGraphWrapper — manual capture/replay (yolox_m only)
optim/yolo/shared/compile_util.py       # attempt_compile() — torch.compile ro→def→eager, reports compile_mode
optim/yolo/shared/tensorrt_wrapper.py   # TensorRTWrapper — ONNX→TRT FP16 engine, FP32 in/out
optim/yolo/shared/stage_profiler.py     # profile_stage_ops()/profile_trt_stage_ops() + compute_speedup_factors() + build_sequential_latency_table()/build_cross_model_sequential_table() — per-op breakdown, Conv_total headline, explicit sentinels, sequential tables
optim/yolo/shared/stage_names.py        # torch-free MODEL_STAGE_NAMES + CANONICAL_STAGES (single source of truth for each model's ordered stage list; mirrored by each optimize.py STAGE_NAMES literal, kept in sync by the test)
optim/yolo/recompute_op_tables.py       # NO-GPU/NO-torch entry point: rebuilds op_speedup_factors.csv + _meta + op_latency_sequential(.csv/_ALL.csv) from EXISTING stage_ops CSVs (importlib-loads stage_profiler/stage_names to bypass the frozen shared/__init__.py)
optim/yolo/tests/test_op_tables.py      # pure-Python fixture tests (no torch) for the join/labeling/sequential/cross-model logic + ast STAGE_NAMES-sync check
optim/yolo/<model>/optimize.py          # 6 per-model pipelines (stages → JSON + stage_ops/ + op_speedup_factors.csv + op_speedup_factors_meta.csv + op_latency_sequential.csv)
optim/yolo/run_all_optimizations.py     # runs all 6, writes optimization_summary.csv + cross_model_op_speedup.csv + op_latency_sequential_ALL.csv
optim/yolo/requirements-tensorrt.txt    # torch-tensorrt 2.4.0 + onnx (TRT stage only)
```
`tensorrt_wrapper.py`, `compile_util.py`, `stage_profiler.py` and `stage_names.py` are
imported directly (e.g. `from optim.yolo.shared.tensorrt_wrapper import TensorRTWrapper`,
`from optim.yolo.shared.compile_util import attempt_compile`, `from
optim.yolo.shared.stage_profiler import profile_stage_ops, compute_speedup_factors,
build_sequential_latency_table`) — `shared/__init__.py` is part of the frozen contract
and is NOT modified. `recompute_op_tables.py` and `tests/test_op_tables.py` instead
**importlib-load** `stage_profiler.py`/`stage_names.py` by file path so they run on a
box with NO torch (the package import would execute the torch-importing `__init__.py`).

### Main notebook
```
utils/notebooks/05_run_yolo_benches.ipynb
```

Key cells in the notebook:
- **pip cells** (`a6c3eff5`, `c63b1148`): install yolox, loguru, ninja, thop
- **cell-2**: set PROJECT_ROOT, verify utils exist
- **Option B** (`cell-7`): `!python -m models.yolo.run_all_baselines` — ~30 min, produces mAP + latency JSON
- **yolo-breakdown-code**: coarse backbone/neck/head CUDA-event breakdown (display only)
- **pip cell** (`tensorrt-pip`): OPTIONAL TensorRT install for the TRT stage — installs the **standalone `tensorrt`** wheel (+ `onnx`), NOT `torch-tensorrt`, so it does **not** touch torch/torchvision and needs **no runtime restart**. Lives at the **END** of notebook 05 (NOT in the setup region). Skip for baseline/protocol.
- **nsys cell** (`aec03edd`): Nsight Systems kernel profiling — intermittent on Colab, run before any torch.profiler cell. Also copies each `{model}_nsys_kernel_breakdown.png` into `outputs/jesussebastian/<model>/charts/` and the global `backbone_device_attribution_nsys.png` into every model's `charts/` (so the zip picks them up); the originals still go to `results/yolo/`.
- **Protocol cell** (`063efe07`): THE main deliverable cell — runs per model:
  latency timing + torch.profiler breakdown + fine-grained charts + all CSVs
- **Zip cell** (`9e5b0374`): zips `outputs/jesussebastian/` and downloads
- **Drive backup cell** (`184258e2`): copies zip to Google Drive

---

## Deliverable tree (per model)

```
outputs/jesussebastian/<model>/
├── config.yaml
├── results/
│   ├── latencies.csv         # raw 1000-iter timings
│   ├── summary.csv           # mean/std/p50/p95/p99/fps/params
│   ├── submodules.csv        # backbone/neck/head % breakdown
│   ├── backbone_ops.csv      # YOLOX/DAMO only — backbone-scoped Conv1x1/Conv3x3/BatchNorm2d/SiLU/... per-op ms
│   ├── model_ops.csv         # YOLOv7/v7x only — GLOBAL (whole-model) op breakdown (flat nn.Sequential, no .backbone)
│   ├── op_speedup_factors.csv# copied from optim run — per-op baseline→stage factors (S3); Conv_total headline row + explicit sentinels, NO blank cells
│   ├── op_speedup_factors_meta.csv # per-stage profiling_granularity (per_op / fused_graph_total_only / trt_coarse_buckets / trt_fused_not_separable / stage_not_run) — explains why a column lacks per-op detail
│   ├── op_latency_sequential.csv # S3+ — per-op ms in every stage + factor_vs_baseline AND factor_vs_previous_stage; Conv_total first, ordered by baseline_ms desc, every cell a number or sentinel
│   ├── system_breakdown.csv  # gpu_compute / mem_copies / cpu_launch / wall
│   └── kernels.csv           # top-5 CUDA kernels (nsys) or aten ops (fallback)
├── traces/
│   └── <model>_trace.json    # chrome://tracing compatible
├── nvidia_profiles/
│   ├── nsys_benchmark.nsys-rep
│   └── nsys_stats.txt
└── charts/
    ├── stacked_latency.png                  # backbone/neck/head stacked bar
    ├── backbone_ops.png                     # YOLOX/DAMO — backbone fine-grained: Conv1x1, Conv3x3, BatchNorm2d, SiLU, etc.
    ├── model_ops.png                        # YOLOv7/v7x — global op breakdown (flat nn.Sequential)
    ├── <model>_nsys_kernel_breakdown.png    # nsys per-op GPU time (copied from results/yolo/ by the nsys cell)
    └── backbone_device_attribution_nsys.png # nsys GPU compute vs memcpy — GLOBAL chart, same file copied into every model's charts/
```

`backbone_ops.png`/`backbone_ops.csv` and `model_ops.png`/`model_ops.csv` are
mutually exclusive per model: a model has a named `.backbone` (YOLOX, DAMO → backbone
files) or it does not (YOLOv7/v7x → global `model_ops` files). The op taxonomy is
identical either way (the protocol cell's `_leaf_op_label`, mirrored in
`stage_profiler.leaf_op_label`).

---

## How to run in a new Colab session (baseline + protocol)

1. Run `00_setup_colab.ipynb` — mounts Drive, clones repo, installs deps (~3 min)
2. In `05_run_yolo_benches.ipynb`: run pip cells (`a6c3eff5`, `c63b1148`) + cell-2
3. **Optional:** Run **Option B** (`cell-7`) — `!python -m models.yolo.run_all_baselines` (~30 min, produces FP32 baseline mAP)
4. Run **Protocol cell** (`063efe07`) — ~10–15 min, generates all deliverables (latency, charts, torch.profiler traces)
5. Run **Zip cell** (`9e5b0374`) or **Drive backup cell** (`184258e2`) to download

To also include TensorRT results: run steps 6–8 below (separate pipeline after protocol is done).

---

## Optimization phase (S3) — `optim/yolo/`

Inference-only optimizations layered on top of the FP32 baselines. Each model has
its own `optimize.py` that benchmarks the baseline, then each optimization stage,
writes `results/yolo/optimized/<model>.json` (one entry per stage), and measures
mAP once on the fully optimized model. `run_all_optimizations.py` aggregates all
six into `results/yolo/optimized/optimization_summary.csv` (+ `speedup_vs_baseline`).

**Per-stage op profiling (S3+)**: immediately after each stage's
`benchmark_inference` (before the in-place mutated model changes again), `optimize.py`
runs a short `torch.profiler` pass via `optim/yolo/shared/stage_profiler.py` and writes
`results/yolo/optimized/<model>/stage_ops/<stage>_ops.csv`
(`op_type, mean_ms, pct_of_total`, n_warmup=10/n_iters=30 — only relative proportions
needed). After all stages, `compute_speedup_factors` joins them into
`results/yolo/optimized/<model>/op_speedup_factors.csv` (per-op
`baseline_ms`, `<stage>_ms`, `<stage>_factor` = baseline_ms/stage_ms; >1 = faster; ops
with baseline <0.1 ms dropped) and copies it to
`outputs/jesussebastian/<model>/results/op_speedup_factors.csv` for the zip.
`run_all_optimizations.py` then writes `results/yolo/optimized/cross_model_op_speedup.csv`
(avg per-op factor across models: `avg_factor_amp`, `avg_factor_compile`,
`avg_factor_trt`). Stages that run as a single fused/replayed launch sequence
(CUDA-graph replay, fused torch.compile graph, TensorRT engine) cannot be decomposed
into per-op kernels — `torch.profiler` sees no per-module forward — so they emit a
single placeholder row (`fused_or_replayed_graph` / `TRT_fused_engine`) and never join
a real op (the honest result: a fused engine has no per-op factor).

**Per-op data completeness (S3++)**: the join above used to leave *silent blank* cells
wherever a stage couldn't be decomposed. `compute_speedup_factors` now fills EVERY cell
with a number or one of five explicit sentinels (FIX D, no blanks): `fused_into_conv`
(BatchNorm folded by conv_bn_fusion — it is genuinely gone from every later eager stage,
NOT mislabeled), `opaque_compiled_graph` (a `fused_or_replayed_graph` stage — every
torch.compile stage, and on damo_yolo_m ALSO conv_bn/amp because compile runs FIRST so
they profile a compiled graph), `trt_fused_not_separable` (the engine fused the op away
or only exposed coarse buckets), `below_threshold`, `stage_not_run` (CSV absent). It also
synthesizes a **`Conv_total` headline row** (sum of every conv-like op) that is populated
**end-to-end including TensorRT** — the one row comparable baseline→…→TRT, since TRT
fuses away the Conv1x1-vs-Conv3x3 split (the per-kernel-size convs themselves get
`trt_fused_not_separable`). A sibling `op_speedup_factors_meta.csv` records each stage's
`profiling_granularity` so a reader knows WHY a column has no per-op detail.
`build_sequential_latency_table` additionally writes per model
`op_latency_sequential.csv` (per-op ms in every stage + `factor_vs_baseline` AND
`factor_vs_previous_stage`); `run_all_optimizations.py` stacks all six into
`op_latency_sequential_ALL.csv` (canonical column set; a stage a model never runs gets
`stage_not_in_pipeline`). The TRT IProfiler stage also emits a `Conv_total` aggregate row
in its own `stage_ops` CSV (FIX B.1).

**Re-run requirement (no fabrication)**: the per-op `stage_ops/*.csv` are GPU artifacts
(gitignored, Colab-only) — there are none in a fresh clone, so all real numbers are
**PENDING the next Colab `python -m optim.yolo.run_all_optimizations`**. The *joining* is
pure CSV arithmetic, so once those CSVs exist `python -m optim.yolo.recompute_op_tables`
rebuilds every table (factors, meta, sequential, cross-model) **with no GPU/torch** — it
importlib-loads `stage_profiler`/`stage_names` to bypass the frozen `shared/__init__.py`.
The labeling/Conv_total/sequential logic is unit-tested locally on synthetic fixtures
(`optim/yolo/tests/test_op_tables.py`, runs torch-free); only the freshly-*emitted* TRT
`Conv_total` row needs a re-profile to appear in the raw stage CSV.

**Frozen contract**: optimize.py never modifies `load.py` / `bench.py` /
`_yolo_coco_dataset.py` / `utils/*`. Post-processing adapters are *imported* from
each `bench.py` (`yolox_adapter`, `yolov7_adapter`, `damo_yolo_adapter`). The AMP
and CUDA-Graph wrappers are `nn.Module` subclasses because `benchmark_inference`
and `evaluate_map` both call `next(model.parameters())` + `model.eval()` (a bare
callable would fail). Baseline mean-latency constants for the speedup column are
hardcoded in `run_all_optimizations.py` (baseline result JSONs are gitignored).

### Per-model optimization map

| Model | Conv+BN fusion | AMP FP16 | CUDA Graphs | torch.compile | TensorRT FP16 |
|---|:--:|:--:|:--:|:--:|:--:|
| yolox_m | ✅ | ✅ | ✅ manual (attempted) | ✅ ro→def³ | ✅ (mAP measured) |
| yolox_l | ✅ | ✅ | via compile³ | ✅ ro→def³ | ✅ (mAP measured) |
| yolox_x | ✅ | ✅ | via compile³ | ✅ ro→def³ | ✅ (mAP measured) |
| yolov7 | already at load¹ | ✅ | via compile³ | ✅ ro→def³ | ✅ (mAP skipped²) |
| yolov7x | already at load¹ | ✅ | via compile³ | ✅ ro→def³ | ✅ (mAP skipped²) |
| damo_yolo_m | ✅ (stage 2) | ✅ (stage 3) | via compile³ | ✅ (stage 1) ro→def³ | ✅ (head.nms=False → mAP measured²) |

**Every model now carries a torch.compile stage (universal, for cross-model comparability).**

¹ yolov7/yolov7x: `load.py` already calls `model.fuse()` (RepConv reparam + Conv/BN
fold) — no BN left, never re-fuse.

² **TensorRT** is the NEW final stage. It is always built from a **fresh
`load_model()`** (pristine FP32) — never the in-place-fused / AMP / compiled object,
because TRT does its own Conv+BN fold + FP16 selection and needs to see the canonical
`Conv→BN→activation` pattern. mAP via the imported adapter works for **YOLOX**
(single-tensor output) and now **DAMO** too: `optimize.py` sets `head.nms=False` on
the fresh DAMO model before export (DAMO's own `tools/converter.py` does the same),
so `ZeroHead.forward_eval` returns the raw `(cls_scores (B,A,80), bbox_preds (B,A,4)
xyxy)` tuple instead of a `BoxList` — that exports cleanly AND is exactly the tuple
`damo_yolo_adapter` consumes, so DAMO's engine records a real `mAP` (`mAP_status="ok"`,
NMS just moves into the adapter like the YOLOX engines). **YOLOv7** (tuple, anchor
decode in `forward`) still cannot be reconstructed from a raw engine → `mAP: null` +
`mAP_status="skipped_output_format_mismatch"`. Any genuine build/run error is still
caught, logged (`status="failed"`, full traceback in `failure_reason`), and the
pipeline continues.

³ **torch.compile** is now a universal stage on every model via the shared
`attempt_compile` (`optim/yolo/shared/compile_util.py`, mirrors Ultralytics'
`attempt_compile`): `torch.compile(mode="reduce-overhead", backend="inductor")`
first — Inductor op-fusion **+ CUDA Graphs** (the launch-overhead collapse, the
only win for flat YOLOv7/x at batch=1) — falling back to `mode="default"`
(Inductor fusion only) then eager. The mode that actually landed is recorded as
`compile_mode` in each model's JSON, so the write-up can tell the launch-overhead
path (reduce-overhead) from the op-fusion path (default) from a no-op (eager). On
yolox_m this is the AUTOMATIC counterpart to the MANUAL `CUDAGraphWrapper` stage;
because `compile_mode` is recorded, the two never double-claim the same win (manual
capture fails on dynamic shapes → reduce-overhead's internal capture hits the same
wall → `compile_mode` drops to `default`). "via compile³" in the table = CUDA Graphs
are reached through reduce-overhead, not a separate manual stage.

### Measured results (T4, batch=1) — pre-torch.compile (AMP was the final stage)

> ⚠️ These are the **AMP-era** numbers (measured before the universal torch.compile
> stage existed). The new `torch_compile` stage now runs **last** on every model
> (just before TensorRT), so the **Final ms / Speedup / Final opt** columns are
> **PENDING the next Colab run** of `python -m optim.yolo.run_all_optimizations` —
> read the new best-native result from the `native_fin` column of
> `optimization_summary.csv` (and `compile_mode` in each `<model>.json`). The
> baseline and mAP columns are unaffected; **do not** treat the Final columns below
> as reflecting torch.compile.

| Model | Baseline ms | Final ms (AMP-era) | Speedup | Final FPS | mAP | Final opt (AMP-era) |
|---|--:|--:|--:|--:|--:|---|
| yolox_m | 21.8 | 18.8 | 1.16× | 53.2 | 0.4745 | AMP (graphs failed) |
| yolox_l | 41.8 | 22.0 | 1.90× | 45.4 | 0.5049 | AMP |
| yolox_x | 75.6 | 33.4 | 2.26× | 29.9 | 0.5232 | AMP |
| yolov7 | 33.9 | 17.9 | 1.90× | 56.0 | 0.5190 | AMP (compile failed) |
| yolov7x | 60.7 | 26.6 | 2.29× | 37.6 | 0.5373 | AMP (compile failed) |
| damo_yolo_m | 25.3 | 15.0 | 1.69× | 66.6 | 0.5100 | compile+fusion+AMP |

No mAP degradation on any model (mAP = optimized-model COCO mAP, seed=42 val2017
2000-img subset, from the latest optim run). Conv+BN fusion alone is a wash on T4 (see caveats).
Full write-up: `results/yolo/S3_OPTIMIZATION_RESULTS.md`.

### TensorRT FP16 (S3+) — numbers PENDING a Colab engine-build run

Not yet benchmarked (TRT must build the engine on the T4). Realistic expectation:
**2–4× over baseline** for the YOLOX models on T4 FP16; YOLOv7/x likely a smaller win
or a clean ONNX-export failure (anchor decode in `forward`); DAMO now exports and
builds (the `head.nms=False` fix — see footnote ²) and is expected to succeed. Run the
pipeline with the TRT requirements installed to populate this table —
`run_all_optimizations.py` prints a baseline→native-final→TRT table at the end and
writes `tensorrt_fp16` rows (with `status`) into `optimization_summary.csv`.

| Model | Baseline ms | native-final ms⁴ | TRT FP16 ms | TRT speedup | mAP_status |
|---|--:|--:|--:|--:|---|
| yolox_m | 21.8 | 18.8 | _TBD_ | _TBD_ | _TBD (ok expected)_ |
| yolox_l | 41.8 | 22.0 | _TBD_ | _TBD_ | _TBD (ok expected)_ |
| yolox_x | 75.6 | 33.4 | _TBD_ | _TBD_ | _TBD (ok expected)_ |
| yolov7 | 33.9 | 17.9 | _TBD_ | _TBD_ | skipped_output_format_mismatch |
| yolov7x | 60.7 | 26.6 | _TBD_ | _TBD_ | skipped_output_format_mismatch |
| damo_yolo_m | 25.3 | 15.0 | _TBD_ | _TBD_ | _TBD (ok expected, head.nms=False)_ |

⁴ The "native-final ms" column still shows the **AMP-era** numbers as placeholders;
the universal torch.compile stage now produces the real native-final (read it from
the `native_fin` column of `optimization_summary.csv`). Both this and the TRT columns
are repopulated by the next Colab run.

### How to run (Colab, separate TensorRT optimization phase)

After the **Protocol cell** finishes (steps 1–4 above), run these steps:

6. Run the **tensorrt-pip cell** (at the end of notebook 05) — installs the standalone `tensorrt` + `onnx`.
   ✅ **No runtime restart needed**: the standalone `tensorrt` wheel has no torch dependency (torch/torchvision stay pinned, benches keep working), and the optimization cell runs in a fresh `python` subprocess that picks up the new package automatically.
7. Run the **optimization cell** (new cell you add):
   ```python
   %cd /content/project-dsai
   !python -m optim.yolo.run_all_optimizations      # all 6 → optimization_summary.csv + summary table
   ```
   This produces:
   - `results/yolo/optimized/<model>.json` (per-model stage details + TRT numbers)
   - `results/yolo/optimized/optimization_summary.csv` (one-row-per-stage table)
   - Prints the baseline→native-final→TRT speedup table to stdout
8. (Optional) Copy optimization results into the deliverable tree so the final zip includes them:
   ```python
   import shutil
   from pathlib import Path
   src = Path("/content/project-dsai/results/yolo/optimized")
   dst = Path("/content/project-dsai/outputs/jesussebastian/_optimization_results")
   # Copy ONLY the human-readable results (optimization_summary.csv, per-model JSON,
   # logs). The TensorRT engines (*.trt/*.ep/*.engine) and ONNX export intermediates
   # (*.onnx + *.onnx.data sidecar) are huge binary build artifacts — leaving them in
   # bloats the deliverable zip to ~1 GB, so they are ignored here.
   shutil.copytree(src, dst, dirs_exist_ok=True,
                   ignore=shutil.ignore_patterns("*.onnx", "*.onnx.data", "*.trt",
                                                  "*.trt.ep", "*.ep", "*.engine", "*.plan"))
   print(f"Copied to {dst}")
   ```
9. Run the **Zip cell** (`9e5b0374`) to download (now includes optimization results + protocol deliverables)
   The zip cell **also** skips `*.onnx`/`*.trt`/`*.ep`/`*.engine` build artifacts as a
   safety net (and prints how many it skipped), so the bundle stays small even if step 8
   was run with the old un-filtered copy.

**TRT timing**: the `tensorrt_fp16` stage adds **~3–5 min per model on the first run**
(ONNX export + engine auto-tuning) and **~10 s on a cached run** — the serialized
engine is written to `results/yolo/optimized/<model>/engine_fp16.trt` and reloaded if
it is newer than that model's `load.py`. A changed `load.py` (weights/preprocessing)
invalidates the cache and forces a rebuild. Engine files are gitignored.

**Why a separate phase?** The Protocol cell must stay pure FP32 (the official baseline
for cross-team comparison). TensorRT optimizations are measured *on top of* the
baseline, not instead of it. The optimization phase can also change torch/torchvision
ABI, so it runs in a separate runtime session.

---

## Per-model preprocessing (for `get_coco_val_subset_yolo`)

| Model | `channel_order` | `scale` |
|---|---|---|
| yolox_m/l/x | `"bgr"` | `1.0` (stays [0,255]) |
| damo_yolo_m | `"rgb"` | `1.0` (stays [0,255]) |
| yolov7, yolov7x | `"rgb"` | `1/255` (→ [0,1]) |

---

## Known issues / caveats

- **nsys CUPTI conflicts**: nsys profiling fails intermittently on Colab when
  `torch.profiler` ran in the same kernel first. Always run the nsys cell
  **before** the protocol cell on a fresh kernel. Retry cell provided in session.
- **yolov7/yolov7x op chart (global fallback)**: these models are flat `nn.Sequential`
  with no `.backbone` attribute, so the protocol cell's `_tag_protocol` falls back to a
  GLOBAL pass — it tags every leaf of the whole model and writes `model_ops.csv` +
  `model_ops.png` ("<model> model — op breakdown (global, flat nn.Sequential)"), NOT the
  backbone-scoped `backbone_ops.csv`/`.png` (those stay YOLOX/DAMO-only). Same op
  taxonomy via `_leaf_op_label`. (Previously these produced an empty
  "No backbone leaves tagged" chart — fixed by the global fallback.)
- **DAMO-YOLO vendor clone**: `load_model()` clones the DAMO-YOLO repo to
  `models/yolo/damo_yolo_m/vendor/` (gitignored) on first run. Needs internet.
- **Colab disk is ephemeral**: all files in `/content/` are wiped on runtime
  disconnect. Only Google Drive persists. Always save to Drive after a run.
- **COCO dataset location**: `/content/drive/MyDrive/dsai_coco/` on Drive.
  `val2017/` images + `annotations/instances_val2017.json` must be present.
- **YOLOv7 requirements warning**: `torch.hub.load` prints numpy/protobuf
  version warnings — harmless, model loads and benchmarks correctly.
- **S3 / Conv+BN fusion is a wash on T4**: folding is mathematically correct but
  gives no measurable speedup (0.95–0.97×, within noise) — cuDNN's batch-norm is
  already well-optimized and the block is memory-bandwidth bound, not launch bound.
  Kept in the pipeline for completeness / the elementary-brick write-up.
- **S3 / CUDA Graphs capture fails on yolox_m**: the forward has dynamic
  shapes/control flow capture can't handle. `CUDAGraphWrapper` raises a clear error;
  `optimize.py` catches it and keeps the AMP model as final (`cuda_graph_fallback_reason`).
- **S3 / torch.compile fails on yolov7 + yolov7x**: the flat `nn.Sequential` deploy
  graph gives TorchInductor nothing to fuse/break on; caught + logged
  (`compile_fallback_reason`), AMP model kept as final. It *succeeds* on
  damo_yolo_m (~1.05×).
- **S3 / AMP output recast**: `AMPWrapper` casts tensors back to FP32 recursively,
  preserving output structure (YOLOX tensor / YOLOv7 tuple / DAMO tuple|BoxList) so
  the imported adapters see baseline dtypes.
- **S3++ / four per-op profiling limitations (handled with sentinels, not blanks)**:
  the per-op breakdown is INTRINSICALLY incomplete for some stages and this is now made
  explicit rather than left blank (see "Per-op data completeness" above). (1) **Every
  torch.compile stage is opaque** — a compiled/replayed graph executes fused Triton/CUDA-
  graph regions that never call submodule forwards, so no leaf hook fires → lone
  `fused_or_replayed_graph` row → `opaque_compiled_graph` in every op cell. This tracks
  `compile_mode≠eager`, NOT model identity (if compile falls back to eager, e.g. yolov7,
  that stage IS per-op). (2) **BatchNorm vanishes after conv_bn_fusion** — it is folded
  into its Conv and replaced by `nn.Identity` (module-based profiler, so it is genuinely
  gone, never a mislabeled kernel) → `fused_into_conv` in the per-op stages at/after
  conv_bn. (3) **TensorRT only exposes coarse buckets** — the IProfiler maps most convs to
  a generic `Conv` that does not join baseline `Conv3x3`/`Conv1x1` → those get
  `trt_fused_not_separable`; the synthesized `Conv_total` row is the comparable aggregate.
  (4) **damo_yolo_m runs torch.compile FIRST**, so conv_bn AND amp also profile a compiled
  graph → only `baseline` (and TRT) carry real per-op data; the rest are
  `opaque_compiled_graph`. `opaque_compiled_graph` takes precedence over `fused_into_conv`
  for a BN inside an opaque stage (the whole stage is unprofilable). Verified by
  `optim/yolo/tests/test_op_tables.py` (torch-free).
- **TRT / build from a FRESH baseline (not the optimized model)**: `optimize.py` calls
  `load_model()` again for the TRT stage. The earlier stages mutate the baseline in
  place (`fuse_conv_bn` turns every BN into `nn.Identity`; damo also wraps it in
  `torch.compile`), which would hide the `Conv→BN→activation` pattern TensorRT's
  matcher fuses. The reload is cheap (checkpoint already cached).
- **TRT / output-structure → mAP**: an engine returns raw tensors, not the baseline
  Python structure. YOLOX = single tensor → `yolox_adapter` works (`mAP_status="ok"`).
  DAMO is exported with `head.nms=False`, so its engine returns the
  `(cls_scores, bbox_preds)` tuple — exactly what `damo_yolo_adapter`'s first branch
  consumes — so DAMO too gets `mAP_status="ok"` (NMS runs in the adapter, not the
  engine). YOLOv7 (tuple, anchor decode in `forward`) cannot be reconstructed →
  `mAP: null`, `mAP_status="skipped_output_format_mismatch"`. A genuine eval error →
  `failed_runtime_error`. Latency timing is unaffected (never inspects the output).
- **TRT / ONNX export quirks**: YOLOX exports cleanly. DAMO's in-`forward` GFL decode +
  NMS returns a `BoxList`, which the TorchScript tracer can't flatten — FIXED by setting
  `head.nms=False` in `damo_yolo_m/optimize.py::_tensorrt_stage` before export (DAMO's own
  `tools/converter.py` does the same), so `forward_eval` returns the raw
  `(cls_scores, bbox_preds)` tuple and ONNX/TRT build cleanly. YOLOv7/x anchor decode in
  the `forward` is still historically fragile to export (partial-backbone export is noted
  in `optimize.py` but intentionally NOT implemented). Any genuine export/build error is
  caught, `status="failed"`, full traceback stored in the stage's `failure_reason`; the
  pipeline keeps going.
- **TRT / engine cache invalidation**: the serialized engine lives at
  `results/yolo/optimized/<model>/engine_fp16.trt` (torch_tensorrt path: `*.trt.ep`).
  It is reused only if it is **newer than that model's `load.py`** (passed as
  `invalidate_if_newer_than`); otherwise it is rebuilt. First build ~3–5 min, cached
  reuse ~10 s. Engine files are gitignored.
- **TRT / install = standalone `tensorrt` (NOT torch-tensorrt)**: the `tensorrt-pip`
  cell / `requirements-tensorrt.txt` install the standalone `tensorrt` (10.x) + `onnx`,
  which have **no torch dependency** — torch stays at the pinned `2.4.1`, the benches
  keep importing, and **no runtime restart is needed**. The wrapper still *tries*
  `torch_tensorrt.compile` first (it prints a harmless "unavailable" notice when that
  package is absent) and then builds via the ONNX → `tensorrt` API path, which is the
  only path that actually builds an engine for these models.
- **TRT / pin `tensorrt<11` — TRT 11 is strongly-typed-only**: an unbounded
  `pip install tensorrt` now resolves to **TensorRT 11.x** (Colab's newer base pulled
  `tensorrt 11.0.0.114`), which REMOVED the weakly-typed precision API the wrapper's
  ONNX path uses — `BuilderFlag.FP16`, `platform_has_fast_fp16`, and
  `NetworkDefinitionCreationFlag.EXPLICIT_BATCH` are all gone (precision in TRT 11 comes
  from the ONNX dtypes, not a builder flag). The engine build then `AttributeError`s at
  `config.set_flag(trt.BuilderFlag.FP16)`. Fix: `requirements-tensorrt.txt` and both
  notebook pip cells pin **`tensorrt<11`** (`tensorrt>=10.0.0,<11`), restoring the tested
  weakly-typed FP16 path. `tensorrt_wrapper.py` also reads the flag via
  `getattr(trt.BuilderFlag, "FP16", None)` and raises a clear "pin `tensorrt<11`" error if
  a TRT 11+ wheel slips in — it never silently builds an FP32 engine mislabeled fp16.
  **If TRT 11 was already imported in the kernel** (e.g. you ran the smoke test once),
  re-running the pinned pip cell downgrades the wheel but you MUST **Runtime ▸ Restart
  session** before the in-kernel smoke test sees 10.x (the `run_all_optimizations`
  subprocess picks it up without a restart).
- **TRT / why we avoid `torch-tensorrt`** (`operator torchvision::nms does not exist`):
  `pip install torch-tensorrt==2.4.0` may pull a different `torch` (e.g. 2.4.0) than the
  project's `torch==2.4.1`, leaving `torchvision==0.19.1` ABI-mismatched, after which
  EVERY `bench.py` dies at `from torchvision.ops import nms` and only a runtime restart
  fixes it. We sidestep this entirely by installing the standalone `tensorrt` (torch
  untouched, no restart). If you ever install `torch-tensorrt` by hand and hit the nms
  error, recover with `!pip install -q torch==2.4.1 torchvision==0.19.1 --index-url
  https://download.pytorch.org/whl/cu121` then Runtime ▸ Restart session. The
  `tensorrt-pip` cell still lives at the END of notebook 05 so a top-to-bottom bench run
  never touches it.

---

## Changes made in this project (vs. original scaffold)

1. **Real-COCO latency input** (all 6 `bench.py`): replaced `torch.randn()`
   with `ds[0][0].unsqueeze(0)` from `get_coco_val_subset_yolo()` — protocol
   now matches stated spec. Seeds fixed to 42 throughout.

2. **Fine-grained `_tag_protocol`** (notebook cell `063efe07`): Conv2d split
   by kernel size (Conv1x1/Conv3x3/Conv5x5/ConvNxN/DepthwConvNxN) + added
   LayerNorm, GroupNorm, GELU, Hardswish, AvgPool2d, Linear, MultiheadAttention,
   Upsample.

3. **Dynamic backbone_ops chart**: height scales with number of op types,
   tab20 palette, wider figure (12 in).

4. **Protocol cell** (`063efe07`): added `PREPROC` dict + real COCO input +
   seeds + `config.yaml` notes updated.

5. **S3 optimization phase** (`optim/yolo/`): new inference-only pipeline —
   Conv+BN fusion, AMP FP16, CUDA Graphs, and torch.compile, layered per model
   with stage-by-stage JSON + aggregated `optimization_summary.csv`. AMP FP16
   gives 1.16–2.29× across all six models with no mAP loss; CUDA Graphs (yolox_m)
   and torch.compile (yolov7/x) fall back gracefully when capture/trace fails.
   See the "Optimization phase (S3)" section above.

6. **TensorRT FP16 stage** (`optim/yolo/shared/tensorrt_wrapper.py` + new final stage
   in all 6 `optimize.py`): `TensorRTWrapper` exports a fresh FP32 baseline to ONNX
   (opset 17) and builds an FP16 engine (torch_tensorrt preferred, ONNX→`tensorrt`
   API fallback), with serialized-engine caching invalidated by `load.py` mtime.
   Stage JSON adds `engine_build_time_s`, `engine_cache_hit`, `status` and `mAP_status`
   (`ok` / `skipped_output_format_mismatch` / `failed_runtime_error`);
   `run_all_optimizations.py` gains a `status` column + a baseline→native-final→TRT
   summary table. The nsys cell (`aec03edd`) now also copies its kernel-breakdown PNGs
   into each `outputs/jesussebastian/<model>/charts/` so the zip bundles them. Numbers
   pending a Colab run. **Install = standalone `tensorrt` (+ `onnx`), not `torch-tensorrt`**:
   it has no torch dependency, so the pinned `torch`/`torchvision` are left intact and
   **no runtime restart** is needed — the optimization phase runs in a fresh subprocess
   that picks up the freshly-installed package (the earlier `torch-tensorrt` path forced
   a restart and could break the benches). New deps in `requirements-tensorrt.txt` /
   cell `tensorrt-pip`.

7. **Universal torch.compile stage** (`optim/yolo/shared/compile_util.py` + a
   `torch_compile` stage in all 6 `optimize.py`): every model now goes through one
   shared `attempt_compile` (mirrors Ultralytics' `attempt_compile`) so the stage is
   directly comparable across models. It tries `torch.compile(mode="reduce-overhead",
   backend="inductor")` (Inductor fusion **+ CUDA Graphs**) → `mode="default"`
   (fusion only) → eager, and records the landed path as **`compile_mode`** in the
   JSON. Added to yolox_m/l/x (previously had none); for yolov7/x the old
   default-backend attempt was replaced with this fallback chain so the flat
   nn.Sequential graph can still get the reduce-overhead launch-overhead collapse;
   damo's two compile calls were routed through the same helper. On yolox_m the new
   stage is the AUTOMATIC counterpart to the existing MANUAL `CUDAGraphWrapper` stage,
   and `compile_mode` keeps the two from double-claiming the launch-overhead win.
   `run_all_optimizations.py`'s summary column was renamed `amp_fin → native_fin`
   (best PyTorch-native stage, normally torch.compile). `compile_util.py` is imported
   directly — `shared/__init__.py` stays frozen. **Latency numbers pending a Colab run**
   (this box has no GPU); the Measured-results table's Final columns are flagged
   PENDING accordingly.

8. **Per-stage op profiling + multiplication factors** (`optim/yolo/shared/stage_profiler.py`
   + a profiling call after every stage in all 6 `optimize.py` + cross-model aggregation
   in `run_all_optimizations.py`): each stage now also gets a short `torch.profiler` pass
   (n_warmup=10/n_iters=30) run **immediately** after its `benchmark_inference` (the models
   are mutated in place, so profiling later would profile the wrong graph). Writes
   `stage_ops/<stage>_ops.csv`, then `compute_speedup_factors` joins all stages into
   `op_speedup_factors.csv` (per-op `baseline_ms/stage_ms`, >1 = faster) and copies it into
   `outputs/jesussebastian/<model>/results/` for the zip; `run_all_optimizations.py` adds
   `cross_model_op_speedup.csv`. Fused/replayed stages (CUDA-graph, fused torch.compile,
   TensorRT) emit a single placeholder row (not decomposable). `stage_profiler.py` is
   imported directly; `shared/__init__.py` stays frozen. **GPU run pending Colab** (this box
   has no torch/GPU — pure-Python factor/aggregation logic was unit-tested locally).

9. **YOLOv7/v7x global op-breakdown fallback** (protocol cell `_tag_protocol`): models with
   no named `.backbone` now tag **every leaf of the whole model** and write `model_ops.csv`
   + `model_ops.png` (global breakdown) instead of an empty backbone chart; YOLOX/DAMO keep
   the unchanged backbone-scoped `backbone_ops.csv`. Same taxonomy via a new local
   `_leaf_op_label` (mirrored in `stage_profiler.leaf_op_label`). The TRT smoke-test cell
   (`optC-trt-smoke`) also gained a **STEP 6 — DAMO-YOLO TRT diagnosis**: it prints the
   stored `status`/`failure_reason` from `damo_yolo_m.json` and re-runs the ONNX export
   live — now **with `head.nms=False`** (the fix, item 10), so it validates that export +
   parse + FP16 build all succeed (a failure there flags a regression). **Notebook GPU run
   pending Colab.**

10. **DAMO-YOLO TensorRT export fix** (`optim/yolo/damo_yolo_m/optimize.py::_tensorrt_stage`
    + smoke-test STEP 6a): every prior DAMO TRT build died at `torch.onnx.export` with
    `RuntimeError: Only tuples, lists and Variables are supported ... received ... BoxList`,
    because `ZeroHead.forward_eval` (with `head.nms=True`, the default) runs the GFL decode +
    multi-class NMS in-forward and returns a custom `BoxList` the TorchScript tracer cannot
    flatten. Fix: set `fresh.head.nms = False` on the pristine model before building the
    engine (the same one-liner DAMO's own `tools/converter.py` uses) → `forward_eval` returns
    the raw `(cls_scores (B,A,80), bbox_preds (B,A,4) xyxy)` tuple → ONNX exports cleanly and
    the FP16 engine builds. That tuple is exactly what `damo_yolo_adapter`'s first branch
    consumes, so `can_eval_map` flips to **True**: DAMO's engine now records a real `mAP`
    (`mAP_status="ok"`) with NMS moved into the adapter (torchvision), identical to how the
    YOLOX engines already work. NO frozen file touched (`load.py`/`bench.py`/`_yolo_coco_dataset.py`/
    `utils/*`/`shared/__init__.py` and even `tensorrt_wrapper.py` are unchanged — the fix is a
    single model-specific attribute toggle). **Colab engine-build run pending.**

11. **Per-op data completeness** (`optim/yolo/shared/stage_profiler.py` rewrite of
    `compute_speedup_factors` + new `build_sequential_latency_table` /
    `build_cross_model_sequential_table`; new `optim/yolo/shared/stage_names.py`,
    `optim/yolo/recompute_op_tables.py`, `optim/yolo/tests/test_op_tables.py`; additive
    tail in all 6 `optimize.py` + `run_all_optimizations.py`): the per-op breakdown had
    four systematic holes (opaque torch.compile stages; BatchNorm gone after conv_bn;
    TRT's coarse `Conv` bucket not joining `Conv3x3`/`Conv1x1`; damo's compile-first
    ordering making conv_bn/amp opaque too). They are now handled HONESTLY rather than left
    blank: every cell is a number or one of five explicit sentinels (`fused_into_conv`,
    `opaque_compiled_graph`, `trt_fused_not_separable`, `below_threshold`, `stage_not_run`;
    `stage_not_in_pipeline` in the cross-model table), a synthesized **`Conv_total`** row is
    populated end-to-end including TensorRT (the headline comparable conv row), and a
    sibling `op_speedup_factors_meta.csv` records each stage's `profiling_granularity`. New
    outputs per model: `op_speedup_factors_meta.csv` + `op_latency_sequential.csv` (per-op
    ms in every stage + `factor_vs_baseline` AND `factor_vs_previous_stage`), plus a stacked
    `op_latency_sequential_ALL.csv`. The join is GPU-free: `recompute_op_tables.py` rebuilds
    every table from EXISTING `stage_ops` CSVs with no torch (importlib-bypassing the frozen
    `shared/__init__.py`), and the logic is unit-tested torch-free on synthetic fixtures.
    NO frozen file touched; NO latency number in `optimization_summary.csv` changed. **The
    raw `stage_ops` CSVs are gitignored Colab artifacts — all real per-op numbers are PENDING
    the next Colab `python -m optim.yolo.run_all_optimizations` (then optionally
    `python -m optim.yolo.recompute_op_tables` for a no-GPU refresh).**
