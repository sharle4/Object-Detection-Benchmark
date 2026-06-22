# YOLO Inference Optimisation

Two-phase pipeline for **High-Speed Object Detection — Inference Optimization**.

**Phase 1 — Diagnostic.** Profile YOLOv5/8/9/10/11 to find where the time
actually goes, quantize each one (PTQ-INT8 via two paths: `torch.ao` and
TensorRT), produce a recap table of latency × mAP. Interpretation with paper
citations: [`ANALYSIS.md`](ANALYSIS.md).

**Phase 2 — Design.** Use the diagnostic to build a new architecture
(`yoloopt_s`) that bakes in every win: re-parameterised RepConvs,
INT8-friendly ReLU6, single SE attention, v10's NMS-free dual head, lean
PAN neck, DFL with `reg_max=8`. Architecture rationale linked to each
profiling finding: [`DESIGN.md`](DESIGN.md).

## Install

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# TensorRT (required only for ptq_tensorrt.py + benchmark int8r):
pip install nvidia-tensorrt pycuda --extra-index-url https://pypi.nvidia.com
```

Set the COCO val2017 path so `benchmark.py` can compute mAP and
`ptq_tensorrt.py` can calibrate on real images:

```powershell
$env:COCO_VAL = "C:\datasets\coco\val2017"
yolo settings datasets_dir=C:\datasets
```

## 1. Layer-wise profile (the *first step*)

```powershell
python profile_ops.py --cfgs yolov5s yolov8s yolov9s yolov10s yolov11s yoloopt_s `
                      --batch 1 --size 640 --iters 100 `
                      --out results/profile
```

`yoloopt_s` is profiled in its fused (deploy) form so the per-op breakdown
reflects what actually runs in production.

For each cfg, writes `<cfg>_ops.csv` (per op bucket: Conv, SiLU, BN, Add, …)
and `<cfg>_modules.csv` (per `nn.Module` class). Console prints a sorted
top-N immediately.

## 2. PTQ INT8 — path A: torch.ao FX

```powershell
python ptq_torch_ao.py --cfgs yolov5s yolov8s yolov11s `
                       --calib 32 --batch 8 --size 640 `
                       --out results/int8_torchao
```

Per-channel symmetric weights, histogram-observer per-tensor activations
(matches Wu et al. 2020 best recipe). YOLOv9/v10 may fall back to dynamic
quant if their Detect head defeats `symbolic_trace`.

## 3. PTQ INT8 — path B: TensorRT EntropyCalibrator2

```powershell
python ptq_tensorrt.py --cfgs yolov5s yolov8s yolov9s yolov10s yolov11s `
                       --coco $env:COCO_VAL `
                       --batch 8 --size 640 `
                       --out results/int8_trt
```

Exports each model to ONNX, then builds a TRT engine with INT8 + FP16
fallback. Calibration cache lives in `calib.cache`.

## 4. Benchmark latency × mAP

```powershell
python benchmark.py --cfgs yolov5s yolov8s yolov9s yolov10s yolov11s `
                    --precisions fp32 fp16 int8r `
                    --batch 1 --size 640 `
                    --out results/benchmark.json
```

CUDA-event-timed median over 200 iterations (20 warmups). `mAP@50:95` via
the Ultralytics validator on COCO val2017.

Add `--no-map` if you only want latency.

## 5. Tableau récap

```powershell
python make_table.py
```

Produces `results/recap.md` with three tables: per-op CUDA-time share,
latency × accuracy, and INT8 speed-up vs FP32. Open it as Markdown.

## 6. The new architecture — YOLO-Opt

```powershell
# Sanity check: build, fuse, count params
python yolo_opt.py

# Fusion correctness self-test (max abs error must be < 1e-4)
python reparam.py

# Train (replace --data with your COCO yaml). Skeleton loss — needs the
# Ultralytics TAL assigner wired in for a real run.
python train_yolo_opt.py --size s --batch 64 --epochs 300 --data coco.yaml

# Then profile and benchmark it alongside the 5 baselines
python profile_ops.py --cfgs yoloopt_s
python benchmark.py   --cfgs yoloopt_s --precisions fp32 fp16 int8r
```

## File map

```
phase 1 — diagnostic
  models.py          unified loader (v5/v8/v9/v10/v11 + yoloopt_s/n)
  profile_ops.py     per-op latency + per-module timing
  ptq_torch_ao.py    FX-graph PTQ INT8
  ptq_tensorrt.py    ONNX export → TRT INT8 engine
  benchmark.py       median latency + mAP for any (cfg, precision) pair
  make_table.py      aggregate everything into recap.md
  ANALYSIS.md        interpretation w/ paper references (the WHY)

phase 2 — design
  yolo_opt.py        new architecture (RepConv backbone, lean PAN, dual head)
  reparam.py         train→deploy fusion (3-branch → single 3×3 conv)
  train_yolo_opt.py  training loop (dual-assignment loss)
  DESIGN.md          architecture rationale, choice by choice
```

## What "phase 1 done" looks like

A populated `results/recap.md` plus a one-paragraph answer to each of
these questions, drawn from your numbers (template in `ANALYSIS.md`):

1. Which op bucket is the biggest non-Conv cost on your hardware?
2. Which version has the best mAP / ms ratio at FP32? At INT8?
3. What is the TRT-INT8 vs FP32 speed-up, and what mAP did you trade?
4. Where is the gap between torch.ao INT8 and TRT INT8 coming from?
5. Which lever from `ANALYSIS.md §9` should you pull first?

## What "phase 2 done" looks like

`yoloopt_s` shows up in `results/recap.md` alongside the 5 baselines and:

- Total CUDA ms is below every baseline at the same input resolution.
- Op breakdown has **0 % BN** and a much smaller Add bucket (rep-fusion).
- Conv share goes UP relative to baselines (because the rest got cheaper).
- INT8-TRT speed-up over FP32 is ≥ 3× (matches DESIGN.md target).
- mAP is within 1 point of YOLOv11s.

If any one of these fails, the design needs to revisit the relevant
DESIGN.md section, not just retune hyperparameters.
