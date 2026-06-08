#!/usr/bin/env bash
# ==============================================================================
# run_nvidia_profilers_ort_trt.sh
#
# Nsight Systems wrapper for RT-DETR exported to ONNX and executed with
# ONNX Runtime TensorRT Execution Provider.
#
# This keeps the same DSAI protocol as the PyTorch baseline:
#   - COCO val2017 fixed subset of 2000 images
#   - seed = 42
#   - batch size = 1
#   - warmup = 50
#   - timed iterations = 1000
#   - post-processing included
#
# The first prebuild pass exports ONNX and builds TensorRT engine caches outside
# the Nsight capture so that the nsys report focuses on inference rather than
# TensorRT engine construction.
# ===============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

COCO_IMAGES_DIR="${COCO_IMAGES_DIR:-/content/coco/val2017}"
ANN_FILE="${COCO_ANN:-${ANN_FILE:-/content/coco/annotations/instances_val2017.json}}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
OWNER="${OWNER:-P6_ORT_TRT_NSYS}"
PRECISION="${PRECISION:-fp16}"
ORT_ONNX_DIR="${ORT_ONNX_DIR:-./onnx_models}"
ORT_CACHE_DIR="${ORT_CACHE_DIR:-./outputs_ort_trt/cache}"
SUBSET_SIZE="${SUBSET_SIZE:-2000}"
SUBSET_SEED="${SUBSET_SEED:-42}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"
BENCH_ITERS="${BENCH_ITERS:-1000}"
MAP_MAX_IMAGES="${MAP_MAX_IMAGES:-2000}"

PROFILE_DIR="${OUTPUT_DIR}/${OWNER}/nvidia_profiles"
mkdir -p "${PROFILE_DIR}"

echo "=============================================="
echo " ORT + TensorRT Nsight Systems profiling"
echo "=============================================="
echo "Project root   : ${PROJECT_ROOT}"
echo "Output dir     : ${OUTPUT_DIR}/${OWNER}"
echo "COCO images    : ${COCO_IMAGES_DIR}"
echo "COCO ann       : ${ANN_FILE}"
echo "Precision      : ${PRECISION}"
echo "ONNX dir       : ${ORT_ONNX_DIR}"
echo "TRT cache dir  : ${ORT_CACHE_DIR}"
echo "Subset size    : ${SUBSET_SIZE}"
echo "Subset seed    : ${SUBSET_SEED}"
echo "Warmup iters   : ${WARMUP_ITERS}"
echo "Bench iters    : ${BENCH_ITERS}"
echo "=============================================="

COMMON_CMD=(
    python -m benchmark.benchmark
    --runtime ort_trt
    --models p6_hf
    --precision "${PRECISION}"
    --coco-images-dir "${COCO_IMAGES_DIR}"
    --ann-file "${ANN_FILE}"
    --subset-size "${SUBSET_SIZE}"
    --subset-seed "${SUBSET_SEED}"
    --batch-size 1
    --map-max-images "${MAP_MAX_IMAGES}"
    --output-dir "${OUTPUT_DIR}"
    --owner "${OWNER}"
    --ort-onnx-dir "${ORT_ONNX_DIR}"
    --ort-cache-dir "${ORT_CACHE_DIR}"
    --skip-profiler
    --skip-viz
    --no-zip
)

PREBUILD_CMD=(
    "${COMMON_CMD[@]}"
    --warmup-iters 1
    --bench-iters 1
    --skip-map
)

NSYS_CMD=(
    "${COMMON_CMD[@]}"
    --warmup-iters "${WARMUP_ITERS}"
    --bench-iters "${BENCH_ITERS}"
)

echo ""
echo "[0/2] Prebuilding ONNX exports and TensorRT engine caches outside nsys..."
"${PREBUILD_CMD[@]}"

echo ""
echo "[1/2] Running Nsight Systems on the full comparable protocol..."
if command -v nsys >/dev/null 2>&1; then
    nsys profile \
        --trace=cuda,nvtx,osrt,cudnn,cublas \
        --cuda-memory-usage=true \
        --python-sampling=true \
        --stats=true \
        --output="${PROFILE_DIR}/nsys_ort_trt_${PRECISION}" \
        --force-overwrite=true \
        "${NSYS_CMD[@]}" \
        > "${PROFILE_DIR}/nsys_ort_trt_${PRECISION}_stdout.txt" \
        2> "${PROFILE_DIR}/nsys_ort_trt_${PRECISION}_stderr.txt"

    echo "  nsys report: ${PROFILE_DIR}/nsys_ort_trt_${PRECISION}.nsys-rep"
else
    echo "  ERROR: nsys not found on PATH. Install Nsight Systems or use an NVIDIA container/Colab image that includes it."
    exit 1
fi

echo ""
echo "[2/2] Exporting text summaries from the Nsight Systems report..."
if command -v nsys >/dev/null 2>&1; then
    nsys stats \
        --report cudaapisum,gpukernsum,gputrace,osrtsum \
        "${PROFILE_DIR}/nsys_ort_trt_${PRECISION}.nsys-rep" \
        > "${PROFILE_DIR}/nsys_ort_trt_${PRECISION}_stats.txt" \
        2> "${PROFILE_DIR}/nsys_ort_trt_${PRECISION}_stats_stderr.txt" || true
fi

echo ""
echo "=============================================="
echo " ORT + TensorRT profiling complete."
echo " Check: ${OUTPUT_DIR}/${OWNER}"
echo "=============================================="
