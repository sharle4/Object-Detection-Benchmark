# ONNX Runtime + TensorRT EP for RT-DETR P6

This is the deployment-runtime path for the professor's requested ONNX Runtime TensorRT Execution Provider experiment. It keeps the same protocol as the previous RT-DETR baseline:

- COCO val2017 fixed subset of 2000 images.
- subset seed = 42.
- batch size = 1.
- 50 warmup iterations.
- 1000 timed iterations.
- same Hugging Face RT-DETR checkpoints: `PekingU/rtdetr_r18vd`, `PekingU/rtdetr_r50vd`, `PekingU/rtdetr_r101vd`.
- same post-processing is included; RT-DETR remains NMS-free.
- Nsight Systems is used for the kernel/API timeline, because `torch.profiler` does not reliably attribute kernels launched by ONNX Runtime/TensorRT.

## 1. Install runtime dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check that ONNX Runtime can see TensorRT:

```bash
python - <<'PY'
import onnxruntime as ort
print(ort.get_available_providers())
assert "TensorrtExecutionProvider" in ort.get_available_providers()
PY
```

If the assertion fails, the Python package is installed but the TensorRT provider is not available on the machine. Use an NVIDIA container or environment with TensorRT libraries installed and visible through `LD_LIBRARY_PATH`.

## 2. Export one model manually, optional

Auto-export is enabled by default in the benchmark. Manual export is useful for debugging:

```bash
python -m benchmark.export_rtdetr_onnx --model r18  --output onnx_models/rtdetr_r18.onnx
python -m benchmark.export_rtdetr_onnx --model r50  --output onnx_models/rtdetr_r50.onnx
python -m benchmark.export_rtdetr_onnx --model r101 --output onnx_models/rtdetr_r101.onnx
```

## 3. Run all RT-DETR models with ORT + TensorRT EP

```bash
export COCO_IMAGES_DIR=/path/to/coco/val2017
export COCO_ANN=/path/to/coco/annotations/instances_val2017.json

# FP16 TensorRT, recommended first experiment
PRECISION=fp16 bash run_full_hf_on_t4_ort_trt.sh

# FP32 TensorRT, useful as a control
PRECISION=fp32 OWNER=P6_ORT_TRT_FP32 bash run_full_hf_on_t4_ort_trt.sh
```

Equivalent direct command:

```bash
python -m benchmark.benchmark \
  --runtime ort_trt \
  --models p6_hf \
  --precision fp16 \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --subset-size 2000 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 50 \
  --bench-iters 1000 \
  --map-max-images 2000 \
  --output-dir ./outputs \
  --owner P6_ORT_TRT \
  --ort-onnx-dir ./onnx_models \
  --ort-cache-dir ./outputs_ort_trt/cache \
  --no-zip
```

## 4. Run all RT-DETR models with Nsight Systems

```bash
export COCO_IMAGES_DIR=/path/to/coco/val2017
export COCO_ANN=/path/to/coco/annotations/instances_val2017.json

PRECISION=fp16 bash benchmark/run_nvidia_profilers_ort_trt.sh
```

The script first performs a 1-iteration prebuild pass to export ONNX files and build TensorRT engine caches outside the Nsight capture. Then it runs the full 50/1000 protocol under `nsys` and writes:

```text
outputs/P6_ORT_TRT_NSYS/nvidia_profiles/nsys_ort_trt_fp16.nsys-rep
outputs/P6_ORT_TRT_NSYS/nvidia_profiles/nsys_ort_trt_fp16_stats.txt
outputs/P6_ORT_TRT_NSYS/results/all_summary.csv
outputs/P6_ORT_TRT_NSYS/results/leaderboard.csv
```

## 5. Compare with previous baselines

Use these rows in the optimisation table requested by the professor:

```text
Model | Backend | Precision | Optimisation | Latency | FPS | mAP | Remarks
R18   | PyTorch eager | FP32 | none | baseline from P6 report | ... | ... | reference
R18   | ONNX Runtime + TensorRT EP | FP16 | ONNX export, TensorRT graph/kernel fusion, FP16 kernels | new result | new FPS | new mAP | note unsupported/fallback ops from nsys/ORT logs
```

For interpretation, check whether `nsys_ort_trt_fp16_stats.txt` shows fewer or shorter CUDA kernels, less CUDA API launch time, or additional host/device copies compared with the PyTorch baseline. The TensorRT engine cache is intentionally enabled so that repeated runs do not include TensorRT build time in the measured inference loop.
