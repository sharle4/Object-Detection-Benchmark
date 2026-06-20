#!/usr/bin/env bash
# ==============================================================================
# Parameterized NVIDIA Nsight Systems profiling wrapper for DSAI P6 benchmarks.
#
# Examples:
#   Baseline FP32 eager:
#     PRECISION=fp32 TORCH_COMPILE=0 bash utils/rt-detr/run_nvidia_profilers.sh
#
#   torch.compile FP32:
#     PRECISION=fp32 TORCH_COMPILE=1 COMPILE_MODE=reduce-overhead bash utils/rt-detr/run_nvidia_profilers.sh
#
#   AMP FP16:
#     PRECISION=amp_fp16 TORCH_COMPILE=0 bash utils/rt-detr/run_nvidia_profilers.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

# ------------------------------------------------------------------------------
# Benchmark protocol parameters
# ------------------------------------------------------------------------------

MODEL_GROUP="${MODEL_GROUP:-p6_hf}"

COCO_IMAGES_DIR="${COCO_IMAGES_DIR:-/content/coco/val2017}"
ANN_FILE="${ANN_FILE:-/content/coco/annotations/instances_val2017.json}"

SUBSET_SIZE="${SUBSET_SIZE:-2000}"
SUBSET_SEED="${SUBSET_SEED:-42}"

BATCH_SIZE="${BATCH_SIZE:-1}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"
BENCH_ITERS="${BENCH_ITERS:-1000}"
MAP_MAX_IMAGES="${MAP_MAX_IMAGES:-2000}"

# ------------------------------------------------------------------------------
# Optimisation parameters
# ------------------------------------------------------------------------------

PRECISION="${PRECISION:-fp32}"                    # allowed: fp32, amp_fp16
TORCH_COMPILE="${TORCH_COMPILE:-0}"              # allowed: 0, 1
COMPILE_MODE="${COMPILE_MODE:-reduce-overhead}"  # default, reduce-overhead, max-autotune

# ------------------------------------------------------------------------------
# Profiling control
# ------------------------------------------------------------------------------

RUN_NSYS="${RUN_NSYS:-1}"

# ------------------------------------------------------------------------------
# Validate options
# ------------------------------------------------------------------------------

case "${PRECISION}" in
    fp32|amp_fp16)
        ;;
    *)
        echo "ERROR: PRECISION must be one of: fp32, amp_fp16"
        exit 1
        ;;
esac

case "${COMPILE_MODE}" in
    default|reduce-overhead|max-autotune)
        ;;
    *)
        echo "ERROR: COMPILE_MODE must be one of: default, reduce-overhead, max-autotune"
        exit 1
        ;;
esac

# ------------------------------------------------------------------------------
# Build optimisation args
# ------------------------------------------------------------------------------

OPT_ARGS=(--precision "${PRECISION}")

if [[ "${TORCH_COMPILE}" == "1" || "${TORCH_COMPILE}" == "true" ]]; then
    OPT_ARGS+=(--torch-compile --compile-mode "${COMPILE_MODE}")
    COMPILE_TAG="compile_${COMPILE_MODE}"
else
    COMPILE_TAG="eager"
fi

RUN_TAG="${RUN_TAG:-${MODEL_GROUP}_${PRECISION}_${COMPILE_TAG}}"

OUTPUT_DIR="${OUTPUT_DIR:-./output/rt-detr}"
OWNER="${OWNER:-P6_${RUN_TAG}}"

NVIDIA_PROFILE_DIR="${OUTPUT_DIR}/${OWNER}/nvidia_profiles"
mkdir -p "${NVIDIA_PROFILE_DIR}"

# ------------------------------------------------------------------------------
# Benchmark command
# ------------------------------------------------------------------------------

NSYS_BENCH_CMD=(
    python -m utils.rt-detr.benchmark
    --owner "${OWNER}"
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
    --skip-map
    --no-zip
    "${OPT_ARGS[@]}"
)

# ------------------------------------------------------------------------------
# Print configuration
# ------------------------------------------------------------------------------

echo "=============================================="
echo " NVIDIA Nsight Systems Profiling"
echo "=============================================="
echo "Project root    : ${PROJECT_ROOT}"
echo "Run tag         : ${RUN_TAG}"
echo "Owner/output    : ${OUTPUT_DIR}/${OWNER}"
echo "Model group     : ${MODEL_GROUP}"
echo "Precision       : ${PRECISION}"
echo "Torch compile   : ${TORCH_COMPILE}"
echo "Compile mode    : ${COMPILE_MODE}"
echo "COCO images     : ${COCO_IMAGES_DIR}"
echo "COCO ann        : ${ANN_FILE}"
echo "Subset size     : ${SUBSET_SIZE}"
echo "Subset seed     : ${SUBSET_SEED}"
echo "Batch size      : ${BATCH_SIZE}"
echo "Warmup iters    : ${WARMUP_ITERS}"
echo "Bench iters     : ${BENCH_ITERS}"
echo "Nsight dir      : ${NVIDIA_PROFILE_DIR}"
echo "=============================================="

# ------------------------------------------------------------------------------
# Nsight Systems
# ------------------------------------------------------------------------------

if [[ "${RUN_NSYS}" == "1" ]]; then
    echo ""
    echo "Running Nsight Systems..."

    if command -v nsys > /dev/null 2>&1; then
        set +e
            nsys profile \
                -t cuda,nvtx \
                -o "${NVIDIA_PROFILE_DIR}/${RUN_TAG}_nsys_benchmark" \
                -f true \
                --sample=none \
                --cpuctxsw=none \
                --stats=false \
                -- "${NSYS_BENCH_CMD[@]}" \
                > "${NVIDIA_PROFILE_DIR}/${RUN_TAG}_nsys_stdout.txt" \
                2> "${NVIDIA_PROFILE_DIR}/${RUN_TAG}_nsys_stderr.txt"
            rc=$?
            set -e

            if [ "$rc" -ne 0 ]; then
                echo "ERROR: nsys profile failed with exit code ${rc}"
                echo "stderr:"
                cat "${NVIDIA_PROFILE_DIR}/${RUN_TAG}_nsys_stderr.txt" || true
            fi

        echo ""
        echo "Nsight Systems report:"
        echo "${NVIDIA_PROFILE_DIR}/${RUN_TAG}_nsys_benchmark.nsys-rep"
    else
        echo "WARNING: nsys not found. Skipping Nsight Systems."
    fi
else
    echo ""
    echo "Skipping Nsight Systems because RUN_NSYS=${RUN_NSYS}"
fi

echo ""
echo "=============================================="
echo "Profiling complete."
echo "Results directory: ${OUTPUT_DIR}/${OWNER}"
echo "=============================================="