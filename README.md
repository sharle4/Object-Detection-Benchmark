# Ultra-High-Speed Object Detection via Aggressive Quantization and Inference Optimization

## Object Detection Micro-Benchmarking & Profiling Suite

---

### Overview

This suite evaluates three torchvision detection models using a closed-loop micro-benchmark protocol with CUDA Event timing, granular sub-module profiling via `torch.profiler`, and publication-quality chart generation.

| Model | Architecture | Backbone | Pretrained |
|-------|-------------|----------|------------|
| Faster R-CNN (R50-FPN) | Two-stage | ResNet-50 + FPN | COCO (v1) |
| Faster R-CNN (R101-FPN) | Two-stage | ResNet-101 + FPN | COCO (v1) |
| Mask R-CNN (R50-FPN) | Two-stage + Mask | ResNet-50 + FPN | COCO (v1) |

### Key Features

- **CUDA Event Timing**: 1000-iteration micro-benchmark with `torch.cuda.Event(enable_timing=True)` — measures true GPU execution time, not CPU submission time.
- **Sub-Module Profiling**: Non-invasive hook injection via `register_forward_pre_hook` + `record_function` to decompose inference into Backbone → FPN → RPN → RoI-Heads → Mask-Head.
- **Backbone Operation Breakdown**: Fine-grained classification of backbone compute into Conv2d vs BatchNorm2d vs ReLU.
- **Chrome Tracing & TensorBoard**: Exports profiler traces for Perfetto UI and TensorBoard visualization.
- **NVIDIA Profiler Integration**: Shell script with `nsys` and `ncu` commands for hardware-level CUDA analysis.
- **Colab-Ready**: Auto-downloads COCO image, manages T4 VRAM with `empty_cache()`, packages results into downloadable `results.zip`.

---

### Project Structure

```
ProjectDSAI2026_2/
├── benchmark/
│   ├── __init__.py               # Package metadata
│   ├── dataset.py                # Single-image loader + auto-download
│   ├── models_setup.py           # Model wrappers + hook injection
│   ├── profiler_utils.py         # CUDA Event timing + torch.profiler
│   ├── benchmark.py              # Main CLI entry point
│   ├── visualize.py              # Chart generation (seaborn/matplotlib)
│   └── run_nvidia_profilers.sh   # nsys / ncu / py-spy commands
├── outputs/                      # Generated at runtime
│   ├── traces/                   # Chrome tracing JSON files
│   ├── tensorboard/              # TensorBoard logs
│   ├── charts/                   # PNG visualizations
│   ├── results/                  # CSV timing data
│   └── results.zip               # Downloadable archive
├── requirements.txt              # Python dependencies
├── setup_colab.sh                # Colab environment setup
├── README.md                     # This file
└── METHODOLOGY.md                # Detailed methodology documentation
```

---

### Quick Start (Google Colab)

#### 1. Enable GPU Runtime
`Runtime` → `Change runtime type` → **T4 GPU**

#### 2. Clone and Setup
```python
# In a Colab cell:
import getpass

token = getpass.getpass("GitLab token: ")

!git clone -b charles https://oauth2:{token}@gitlab.telecom-paris.fr/dsai/projects-2026/ProjectDSAI2026_2.git
%cd ProjectDSAI2026_2
!bash setup_colab.sh
```

#### 3. Run the Benchmark
```python
# Full benchmark (all 3 models, 1000 iterations each):
!python -m benchmark.benchmark

# Quick test (single model, 10 iterations):
!python -m benchmark.benchmark --models faster_rcnn_r50 --bench-iters 10 --warmup-iters 5

# Timing only (skip torch.profiler overhead):
!python -m benchmark.benchmark --skip-profiler
```

#### 4. View Results
```python
# TensorBoard:
%load_ext tensorboard
%tensorboard --logdir outputs/tensorboard

# Download results:
from google.colab import files
files.download('outputs/results.zip')
```

---

### CLI Reference

```
python -m benchmark.benchmark [OPTIONS]

Options:
  --image-path PATH       Path to representative image (default: auto-download COCO 397133)
  --output-dir DIR        Output directory (default: ./outputs)
  --models NAMES          Comma-separated model list or "all" (default: all)
                          Options: faster_rcnn_r50, faster_rcnn_r101, mask_rcnn_r50
  --warmup-iters N        Warmup iterations before timing (default: 50)
  --bench-iters N         Timed iterations with CUDA Events (default: 1000)
  --skip-profiler         Skip torch.profiler pass (CUDA Event timing only)
  --skip-viz              Skip chart generation
  --no-zip                Do not create results.zip
```

---

### Output Files

| File | Description |
|------|-------------|
| `results/latencies.csv` | Per-iteration latency (ms) for each model |
| `results/summary.csv` | Mean, std, FPS, sub-module times for each model |
| `traces/<model>_trace.json` | Chrome Tracing JSON — open in [Perfetto UI](https://ui.perfetto.dev/) or `chrome://tracing` |
| `tensorboard/<model>/` | TensorBoard event files — view with `%tensorboard` |
| `charts/stacked_latency.png` | Stacked bar chart: sub-module latency decomposition |
| `charts/backbone_ops.png` | Grouped bars: Conv2d vs BatchNorm vs ReLU in backbone |
| `charts/latency_distribution.png` | Violin plot of 1000-run latency distributions |
| `charts/comparison_table.png` | Rendered summary table |

---

### NVIDIA Hardware Profiling

For deeper CUDA-level analysis beyond `torch.profiler`:

```bash
# Run from the project root:
bash benchmark/run_nvidia_profilers.sh
```

This generates:
- `nsys_benchmark.nsys-rep` — System timeline (open in Nsight Systems GUI)
- `ncu_benchmark.ncu-rep` — Per-kernel compute/memory analysis (open in Nsight Compute GUI)
- `pyspy_flamegraph.svg` — Python CPU flamegraph (open in browser)

---

### Methodology

See [METHODOLOGY.md](METHODOLOGY.md) for a detailed explanation of:
- Why `torch.cuda.Event` is used instead of `time.time()`
- The hook injection strategy and its overhead
- Warmup justification and GPU clock stabilization
- Statistical protocol (1000 iterations, mean ± std)
- Known limitations and caveats

---

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 2.0 with CUDA support
- torchvision ≥ 0.15
- NVIDIA GPU (tested on T4 16GB)
- See `requirements.txt` for full dependency list

---

### License

Academic use — DSAI 2026 Project 2.
