#!/usr/bin/env bash
# ==============================================================================
# run_nvidia_profilers.sh — NVIDIA Profiling Tool Commands
# ==============================================================================
#
# This script contains the exact CLI commands to run NVIDIA's hardware-level
# profiling tools on the benchmarking suite. These tools provide deeper
# CUDA-level analysis than torch.profiler, including:
#
# - nsys (Nsight Systems): System-wide timeline trace showing CPU/GPU
#   interaction, kernel launches, memory transfers, and NVTX annotations.
#
# - ncu (Nsight Compute): Per-kernel analysis showing compute utilization,
#   memory throughput, occupancy, and whether kernels are compute-bound
#   or memory-bound.
#
# - py-spy: Python-level profiling to identify CPU overhead from data
#   loading, Python object creation, and NMS post-processing.
#
# IMPORTANT: These tools may not be available in all Colab environments.
# Run setup_colab.sh first to attempt installation.
#
# Usage:
#   bash benchmark/run_nvidia_profilers.sh
#
# ==============================================================================

set -euo pipefail

# Configuration
OUTPUT_DIR="./outputs/nvidia_profiles"
BENCH_SCRIPT="benchmark.benchmark"
BENCH_MODELS="${BENCH_MODELS:-p6_hf}"
NCU_MODEL="${NCU_MODEL:-rtdetr_hf_r50}"
mkdir -p "${OUTPUT_DIR}"

echo "=============================================="
echo " NVIDIA Hardware-Level Profiling"
echo "=============================================="

# ==============================================================================
# 1. Nsight Systems (nsys) — System-Wide Timeline
# ==============================================================================
#
# This captures a timeline of:
#   - CUDA API calls (cudaMalloc, cudaLaunchKernel, cudaMemcpy)
#   - CUDA kernels (actual GPU execution)
#   - NVTX ranges (from torch.profiler.record_function labels)
#   - OS runtime (thread scheduling, CPU utilization)
#   - cuDNN library calls
#
# The output .nsys-rep file should be downloaded and opened in the
# Nsight Systems GUI on your local machine for interactive analysis.
# ==============================================================================

echo ""
echo "[1/3] Running Nsight Systems (nsys)..."
echo "       This captures a full system timeline."
echo ""

if command -v nsys &> /dev/null; then
    nsys profile \
        --trace=cuda,nvtx,osrt,cudnn \
        --cuda-memory-usage=true \
        --output="${OUTPUT_DIR}/nsys_benchmark" \
        --force-overwrite=true \
        --stats=true \
        python -m ${BENCH_SCRIPT} \
            --models ${BENCH_MODELS} \
            --bench-iters 100 \
            --warmup-iters 20 \
            --skip-profiler \
            --skip-viz \
            --no-zip

    echo ""
    echo "  nsys report saved to: ${OUTPUT_DIR}/nsys_benchmark.nsys-rep"
    echo "  Download and open in Nsight Systems GUI for analysis."
else
    echo "  WARNING: nsys not found. Skipping."
    echo "  Run 'bash setup_colab.sh' to install."
fi

# ==============================================================================
# 2. Nsight Compute (ncu) — Per-Kernel Analysis
# ==============================================================================
#
# WARNING: ncu is VERY slow — it replays each kernel multiple times to
# collect hardware counters. Limit to a small number of iterations.
#
# This provides per-kernel metrics:
#   - Compute throughput (% of peak FLOPS)
#   - Memory throughput (% of peak bandwidth)
#   - Occupancy (% of max warps)
#   - Whether the kernel is compute-bound or memory-bound
#
# Useful for identifying optimization targets (e.g., a Conv2d kernel
# running at only 30% compute utilization → possible memory bottleneck).
# ==============================================================================

echo ""
echo "[2/3] Running Nsight Compute (ncu)..."
echo "       WARNING: This is slow. Profiling only 5 iterations."
echo ""

if command -v ncu &> /dev/null; then
    ncu \
        --set full \
        --target-processes all \
        --launch-skip 50 \
        --launch-count 100 \
        --output "${OUTPUT_DIR}/ncu_benchmark" \
        --force-overwrite \
        python -m ${BENCH_SCRIPT} \
            --models ${NCU_MODEL} \
            --bench-iters 5 \
            --warmup-iters 50 \
            --skip-profiler \
            --skip-viz \
            --no-zip

    echo ""
    echo "  ncu report saved to: ${OUTPUT_DIR}/ncu_benchmark.ncu-rep"
    echo "  Download and open in Nsight Compute GUI for analysis."
else
    echo "  WARNING: ncu not found. Skipping."
    echo "  Run 'bash setup_colab.sh' to install."
fi

# ==============================================================================
# 3. py-spy — Python-Level CPU Profiling (Optional)
# ==============================================================================
#
# py-spy profiles the Python interpreter itself (no CUDA awareness).
# Useful for identifying:
#   - Python overhead in pre/post-processing
#   - GIL contention
#   - Slow Python object creation (e.g., list comprehensions in NMS)
#   - Data loading bottlenecks
#
# Output: An SVG flamegraph that can be opened in any browser.
# ==============================================================================

echo ""
echo "[3/3] Running py-spy (Python CPU profiler)..."
echo ""

if command -v py-spy &> /dev/null; then
    py-spy record \
        --output "${OUTPUT_DIR}/pyspy_flamegraph.svg" \
        --format speedscope \
        --subprocesses \
        -- python -m ${BENCH_SCRIPT} \
            --models ${BENCH_MODELS} \
            --bench-iters 100 \
            --warmup-iters 20 \
            --skip-profiler \
            --skip-viz \
            --no-zip

    echo ""
    echo "  Flamegraph saved to: ${OUTPUT_DIR}/pyspy_flamegraph.svg"
    echo "  Open in a browser or at https://www.speedscope.app/"
else
    echo "  WARNING: py-spy not found. Skipping."
    echo "  Install with: pip install py-spy"
fi

echo ""
echo "=============================================="
echo " Profiling complete. Check ${OUTPUT_DIR}/ for results."
echo "=============================================="
