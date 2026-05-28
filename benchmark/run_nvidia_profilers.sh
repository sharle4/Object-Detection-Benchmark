#!/usr/bin/env bash
# ==============================================================================
# run_nvidia_profilers.sh — Nsight / py-spy profiling wrapper for the FULL HF
# benchmark protocol.
#
# This script runs the same benchmark protocol as the regular full benchmark,
# but wraps it with Nsight Systems / Nsight Compute / py-spy when available.
#
# Protocol:
#   - COCO val2017
#   - fixed subset of 2000 images
#   - seed = 42
#   - batch size = 1
#   - warmup = 50
#   - timed iterations = 1000
#
# For Nsight we keep --skip-profiler to avoid nesting torch.profiler inside nsys
# traces. The benchmark command itself is otherwise the same protocol.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

OUTPUT_DIR="${OUTPUT_DIR:-./outputs/P6}"
MODEL_GROUP="${MODEL_GROUP:-p6_hf}"

COCO_IMAGES_DIR="${COCO_IMAGES_DIR:-/content/coco/val2017}"
ANN_FILE="${ANN_FILE:-/content/coco/annotations/instances_val2017.json}"
SUBSET_SIZE="${SUBSET_SIZE:-2000}"
SUBSET_SEED="${SUBSET_SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-1}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"
BENCH_ITERS="${BENCH_ITERS:-1000}"
MAP_MAX_IMAGES="${MAP_MAX_IMAGES:-2000}"

NVIDIA_PROFILE_DIR="${OUTPUT_DIR}/nvidia_profiles"
mkdir -p "${NVIDIA_PROFILE_DIR}"

echo "=============================================="
echo " NVIDIA Hardware-Level Profiling"
echo "=============================================="
echo "Project root   : ${PROJECT_ROOT}"
echo "Output dir     : ${OUTPUT_DIR}"
echo "Model group    : ${MODEL_GROUP}"
echo "COCO images    : ${COCO_IMAGES_DIR}"
echo "COCO ann       : ${ANN_FILE}"
echo "Subset size    : ${SUBSET_SIZE}"
echo "Subset seed    : ${SUBSET_SEED}"
echo "Batch size     : ${BATCH_SIZE}"
echo "Warmup iters   : ${WARMUP_ITERS}"
echo "Bench iters    : ${BENCH_ITERS}"
echo "=============================================="

BASE_BENCH_CMD=(
    python -m benchmark.benchmark
    --models "${MODEL_GROUP}"
    --coco-images-dir "${COCO_IMAGES_DIR}"
    --ann-file "${ANN_FILE}"
    --subset-size "${SUBSET_SIZE}"
    --subset-seed "${SUBSET_SEED}"
    --batch-size "${BATCH_SIZE}"
    --warmup-iters "${WARMUP_ITERS}"
    --bench-iters "${BENCH_ITERS}"
    --map-max-images "${MAP_MAX_IMAGES}"
    --output-dir "${OUTPUT_DIR}"
    --no-zip
)

NSYS_BENCH_CMD=(
    python -m benchmark.benchmark
    --models "${MODEL_GROUP}"
    --coco-images-dir "${COCO_IMAGES_DIR}"
    --ann-file "${ANN_FILE}"
    --subset-size "${SUBSET_SIZE}"
    --subset-seed "${SUBSET_SEED}"
    --batch-size "${BATCH_SIZE}"
    --warmup-iters "${WARMUP_ITERS}"
    --bench-iters "${BENCH_ITERS}"
    --map-max-images "${MAP_MAX_IMAGES}"
    --output-dir "${OUTPUT_DIR}"
    --skip-profiler
    --skip-viz
    --no-zip
)

NCU_BENCH_CMD=(
    python -m benchmark.benchmark
    --models "${MODEL_GROUP}"
    --coco-images-dir "${COCO_IMAGES_DIR}"
    --ann-file "${ANN_FILE}"
    --subset-size "${SUBSET_SIZE}"
    --subset-seed "${SUBSET_SEED}"
    --batch-size "${BATCH_SIZE}"
    --warmup-iters "${WARMUP_ITERS}"
    --bench-iters 5
    --map-max-images 20
    --output-dir "${OUTPUT_DIR}"
    --skip-profiler
    --skip-viz
    --no-zip
)

PYSPY_CMD=(
    python -m benchmark.benchmark
    --models "${MODEL_GROUP}"
    --coco-images-dir "${COCO_IMAGES_DIR}"
    --ann-file "${ANN_FILE}"
    --subset-size "${SUBSET_SIZE}"
    --subset-seed "${SUBSET_SEED}"
    --batch-size "${BATCH_SIZE}"
    --warmup-iters "${WARMUP_ITERS}"
    --bench-iters 100
    --map-max-images 20
    --output-dir "${OUTPUT_DIR}"
    --skip-profiler
    --skip-viz
    --no-zip
)

echo ""
echo "[1/3] Running Nsight Systems (nsys)..."
echo "       Full protocol command, wrapped with system timeline capture."
echo ""

if command -v nsys &> /dev/null; then
    nsys profile \
        --trace=cuda,nvtx,osrt,cudnn \
        --cuda-memory-usage=true \
        --output="${NVIDIA_PROFILE_DIR}/nsys_benchmark" \
        --force-overwrite=true \
        --stats=true \
        --python-sampling=true \
        "${NSYS_BENCH_CMD[@]}"

    echo ""
    echo "  nsys report saved to: ${NVIDIA_PROFILE_DIR}/nsys_benchmark.nsys-rep"
else
    echo "  WARNING: nsys not found. Skipping."
    echo "  Run 'bash setup_colab.sh' to install."
fi

echo ""
echo "[2/3] Running Nsight Compute (ncu)..."
echo "       Same protocol inputs, but only 5 timed iterations because ncu is slow."
echo ""

if command -v ncu &> /dev/null; then
    ncu \
        --set full \
        --target-processes all \
        --launch-skip 50 \
        --launch-count 100 \
        -o "${NVIDIA_PROFILE_DIR}/ncu_benchmark" \
        --force-overwrite \
        "${NCU_BENCH_CMD[@]}"

    echo ""
    echo "  ncu report saved to: ${NVIDIA_PROFILE_DIR}/ncu_benchmark.ncu-rep"
else
    echo "  WARNING: ncu not found. Skipping."
    echo "  Run 'bash setup_colab.sh' to install."
fi

echo ""
echo "[3/3] Running py-spy (Python CPU profiler)..."
echo "       Same protocol inputs, Python-side profiling only."
echo ""

if command -v py-spy &> /dev/null; then
    py-spy record \
        --output "${NVIDIA_PROFILE_DIR}/pyspy_flamegraph.svg" \
        --format speedscope \
        --subprocesses \
        -- "${PYSPY_CMD[@]}"

    echo ""
    echo "  Flamegraph saved to: ${NVIDIA_PROFILE_DIR}/pyspy_flamegraph.svg"
else
    echo "  WARNING: py-spy not found. Skipping."
    echo "  Install with: pip install py-spy"
fi

echo ""
echo "=============================================="
echo " Profiling complete. Check ${OUTPUT_DIR}/ for results."
echo "=============================================="