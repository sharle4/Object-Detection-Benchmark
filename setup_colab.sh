#!/usr/bin/env bash
# ==============================================================================
# setup_colab.sh — Environment Setup for Google Colab (NVIDIA T4)
# ==============================================================================
# This script prepares a fresh Colab runtime for the benchmarking suite.
# Run this as the FIRST cell in your notebook:
#   !bash setup_colab.sh
# ==============================================================================

set -euo pipefail

echo "=============================================="
echo " Object Detection Micro-Benchmark — Colab Setup"
echo "=============================================="

# --------------------------------------------------------------------------
# 1. Verify GPU availability
# --------------------------------------------------------------------------
echo ""
echo "[1/4] Checking GPU..."
if ! command -v nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found. Please enable GPU runtime:"
    echo "  Runtime -> Change runtime type -> T4 GPU"
    exit 1
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "GPU check passed."

# --------------------------------------------------------------------------
# 2. Install Python dependencies
# --------------------------------------------------------------------------
echo ""
echo "[2/4] Installing Python dependencies..."
pip install -q torch torchvision matplotlib seaborn pandas numpy tqdm Pillow

# --------------------------------------------------------------------------
# 3. Install NVIDIA Nsight Systems (nsys) if missing
# --------------------------------------------------------------------------
echo ""
echo "[3/4] Checking NVIDIA Nsight Systems..."
if command -v nsys &> /dev/null; then
    echo "nsys already installed: $(nsys --version 2>&1 | head -1)"
else
    echo "nsys not found. Installing..."
    # Colab runs Ubuntu — install from NVIDIA's CUDA repository
    apt-get update -qq
    apt-get install -y -qq nsight-systems 2>/dev/null || {
        echo "WARNING: Could not install nsys from default repos."
        echo "Attempting manual installation..."
        # Fallback: install from NVIDIA's CUDA toolkit extras
        apt-get install -y -qq cuda-nsight-systems-12-* 2>/dev/null || {
            echo "WARNING: nsys installation failed. Timeline profiling via nsys"
            echo "will not be available. torch.profiler will still work."
        }
    }
fi

# --------------------------------------------------------------------------
# 4. Install NVIDIA Nsight Compute (ncu) if missing
# --------------------------------------------------------------------------
echo ""
echo "[4/4] Checking NVIDIA Nsight Compute..."
if command -v ncu &> /dev/null; then
    echo "ncu already installed: $(ncu --version 2>&1 | head -1)"
else
    echo "ncu not found. Installing..."
    apt-get install -y -qq nsight-compute 2>/dev/null || {
        apt-get install -y -qq cuda-nsight-compute-12-* 2>/dev/null || {
            echo "WARNING: ncu installation failed. Per-kernel analysis via ncu"
            echo "will not be available. torch.profiler will still work."
        }
    }
fi

echo ""
echo "=============================================="
echo " Setup complete. You can now run the benchmark:"
echo "   python -m benchmark.benchmark"
echo "=============================================="
