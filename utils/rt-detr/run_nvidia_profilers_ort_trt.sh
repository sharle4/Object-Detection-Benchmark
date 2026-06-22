#!/usr/bin/env bash
# ==============================================================================
# run_nvidia_profilers_ort_trt.sh
#
# Model-by-model Nsight Systems profiling for RT-DETR exported to ONNX and run with
# ONNX Runtime + TensorRT Execution Provider.
#
# Why model-by-model?
#   Profiling all RT-DETR variants in one Nsight capture can generate a huge
#   .qdstrm/.qdstream file and fail during Nsight import. This script profiles
#   R18, R50 and R101 separately.
#
# Output per model:
#   output/rt-detr/<OWNER>/<model_name>/nvidia_profiles/nsys_benchmark.nsys-rep
#   output/rt-detr/<OWNER>/<model_name>/nvidia_profiles/nsys_stats.txt
#   output/rt-detr/<OWNER>/<model_name>/nvidia_profiles/nsys_stdout.txt
#   output/rt-detr/<OWNER>/<model_name>/nvidia_profiles/nsys_stderr.txt
#
# Example:
#   PRECISION=fp32 OWNER=P6_ORT_TRT_FP32 bash utils/rt-detr/run_nvidia_profilers_ort_trt.sh
#
# One model only:
#   PRECISION=fp32 OWNER=P6_ORT_TRT_R50_NSYS NSYS_MODELS=rtdetr_ort_trt_r50 \
#     bash utils/rt-detr/run_nvidia_profilers_ort_trt.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

# ------------------------------------------------------------------------------
# User-configurable variables
# ------------------------------------------------------------------------------

COCO_IMAGES_DIR="${COCO_IMAGES_DIR:-/content/coco/val2017}"
ANN_FILE="${COCO_ANN:-${ANN_FILE:-/content/coco/annotations/instances_val2017.json}}"

OUTPUT_DIR="${OUTPUT_DIR:-./output/rt-detr}"
OWNER="${OWNER:-P6_ORT_TRT_NSYS}"

PRECISION="${PRECISION:-fp16}"              # fp32 or fp16
ORT_ONNX_DIR="${ORT_ONNX_DIR:-./output/rt-detr/onnx_models}"
ORT_CACHE_DIR="${ORT_CACHE_DIR:-./output/rt-detr/ort_trt_cache}"

SUBSET_SIZE="${SUBSET_SIZE:-2000}"
SUBSET_SEED="${SUBSET_SEED:-42}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"
BENCH_ITERS="${BENCH_ITERS:-1000}"
MAP_MAX_IMAGES="${MAP_MAX_IMAGES:-2000}"

# Default: profile the three RT-DETR models separately.
# You can override with:
#   NSYS_MODELS=rtdetr_ort_trt_r50
# or:
#   NSYS_MODELS="rtdetr_ort_trt_r18 rtdetr_ort_trt_r50"
NSYS_MODELS="${NSYS_MODELS:-rtdetr_ort_trt_r18 rtdetr_ort_trt_r50 rtdetr_ort_trt_r101}"

# Keep mAP outside the Nsight capture by default. Nsight should measure inference
# system behaviour, not COCO evaluation overhead.
NSYS_SKIP_MAP="${NSYS_SKIP_MAP:-1}"

# Prebuild ONNX exports and TensorRT engine caches before profiling.
PREBUILD="${PREBUILD:-1}"

# Lighter Nsight tracing. Add cudnn,cublas only if you really need them.
NSYS_TRACE="${NSYS_TRACE:-cuda,nvtx}"

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

die() {
    echo "ERROR: $*" >&2
    exit 1
}

require_file_or_dir() {
    local path="$1"
    local description="$2"
    if [ ! -e "$path" ]; then
        die "${description} does not exist: ${path}"
    fi
}

normalize_model_list() {
    # Accept comma-separated or space-separated model lists.
    echo "$1" | tr ',' ' '
}

model_key_from_name() {
    local name="$1"
    case "$name" in
        r18|rtdetr_hf_r18|rtdetr_ort_trt_r18)
            echo "r18"
            ;;
        r50|rtdetr_hf_r50|rtdetr_ort_trt_r50)
            echo "r50"
            ;;
        r101|rtdetr_hf_r101|rtdetr_ort_trt_r101)
            echo "r101"
            ;;
        *)
            die "Unsupported NSYS model '${name}'. Use r18/r50/r101 or rtdetr_ort_trt_r18/r50/r101."
            ;;
    esac
}

canonical_model_from_key() {
    local key="$1"
    echo "rtdetr_ort_trt_${key}"
}

precision_tag() {
    case "$PRECISION" in
        fp16)
            echo "fp16"
            ;;
        fp32)
            echo "fp32"
            ;;
        *)
            die "Unsupported PRECISION='${PRECISION}'. Use fp32 or fp16 for ORT+TensorRT."
            ;;
    esac
}

find_qdstream_file() {
    local profile_dir="$1"
    find "$profile_dir" -maxdepth 1 -type f \( -name "*.qdstrm" -o -name "*.qdstream" \) | head -n 1
}

find_qdstrm_importer() {
    if command -v QdstrmImporter >/dev/null 2>&1; then
        command -v QdstrmImporter
        return 0
    fi

    find /usr/local /opt /usr -type f -name QdstrmImporter 2>/dev/null | head -n 1
}

make_common_cmd() {
    local model="$1"
    local warmup="$2"
    local bench="$3"
    local skip_map="$4"

    local cmd=(
        python -m utils.rt-detr.benchmark
        --runtime ort_trt
        --models "$model"
        --precision "$PRECISION"
        --coco-images-dir "$COCO_IMAGES_DIR"
        --ann-file "$ANN_FILE"
        --subset-size "$SUBSET_SIZE"
        --subset-seed "$SUBSET_SEED"
        --batch-size 1
        --map-max-images "$MAP_MAX_IMAGES"
        --output-dir "$OUTPUT_DIR"
        --owner "$OWNER"
        --ort-onnx-dir "$ORT_ONNX_DIR"
        --ort-cache-dir "$ORT_CACHE_DIR"
        --warmup-iters "$warmup"
        --bench-iters "$bench"
        --skip-profiler
        --skip-viz
        --no-zip
    )

    if [ "$skip_map" = "1" ]; then
        cmd+=(--skip-map)
    fi

    printf '%q ' "${cmd[@]}"
}

run_prebuild() {
    local model="$1"

    echo ""
    echo "[prebuild] ${model}: export ONNX and build/reuse TensorRT cache outside Nsight"

    # Use a tiny run to trigger ONNX export and TensorRT engine cache creation.
    local prebuild_cmd
    prebuild_cmd="$(make_common_cmd "$model" 1 1 1)"

    echo "[prebuild] command: ${prebuild_cmd}"
    bash -lc "$prebuild_cmd"
}

run_nsys_for_model() {
    local input_model="$1"
    local key
    local model
    local tag
    local short_name
    local model_dir
    local profile_dir
    local profile_base
    local nsys_cmd
    local rc
    local qd_file
    local importer

    key="$(model_key_from_name "$input_model")"
    model="$(canonical_model_from_key "$key")"
    tag="$(precision_tag)"
    short_name="${model}_${tag}"

    model_dir="${OUTPUT_DIR}/${OWNER}/${short_name}"
    profile_dir="${model_dir}/nvidia_profiles"
    profile_base="${profile_dir}/nsys_benchmark"

    mkdir -p "$profile_dir"

    echo ""
    echo "======================================================================"
    echo " Nsight Systems: ${model} (${PRECISION})"
    echo "======================================================================"
    echo "Model dir      : ${model_dir}"
    echo "Profile dir    : ${profile_dir}"
    echo "Report target  : ${profile_base}.nsys-rep"
    echo "Warmup iters   : ${WARMUP_ITERS}"
    echo "Bench iters    : ${BENCH_ITERS}"
    echo "Nsight trace   : ${NSYS_TRACE}"
    echo "Skip mAP in nsys capture: ${NSYS_SKIP_MAP}"
    echo "======================================================================"

    if [ "$PREBUILD" = "1" ]; then
        run_prebuild "$model"
    fi

    # Clean only this model's Nsight outputs.
    rm -f "${profile_base}.nsys-rep"
    rm -f "${profile_base}.sqlite"
    rm -f "${profile_base}.qdstrm"
    rm -f "${profile_base}.qdstream"
    rm -f "${profile_dir}/nsys_stats.txt"
    rm -f "${profile_dir}/nsys_stdout.txt"
    rm -f "${profile_dir}/nsys_stderr.txt"
    rm -f "${profile_dir}/nsys_stats_stderr.txt"
    rm -f "${profile_dir}/qdstrm_import_stdout.txt"
    rm -f "${profile_dir}/qdstrm_import_stderr.txt"

    nsys_cmd="$(make_common_cmd "$model" "$WARMUP_ITERS" "$BENCH_ITERS" "$NSYS_SKIP_MAP")"

    echo ""
    echo "[nsys] command under profiler:"
    echo "$nsys_cmd"

    nsys_tmp_dir="/tmp/dsai_nsys_${OWNER}_${short_name}_$$"
    rm -rf "$nsys_tmp_dir"
    mkdir -p "$nsys_tmp_dir"
    export TMPDIR="$nsys_tmp_dir"

    echo "[nsys] TMPDIR: ${TMPDIR}"

    echo ""
    echo "[nsys] actual nsys command:"
    echo "nsys profile -t ${NSYS_TRACE} -o ${profile_base} -f true -- bash -lc \"${nsys_cmd}\""

    set +e
    nsys profile \
        -t "$NSYS_TRACE" \
        -o "$profile_base" \
        -f true \
        -- bash -lc "$nsys_cmd" \
        > "${profile_dir}/nsys_stdout.txt" \
        2> "${profile_dir}/nsys_stderr.txt"
    rc=$?
    set -e

    if [ "$rc" -ne 0 ]; then
        echo "[nsys] ERROR: nsys profile failed with exit code ${rc} for ${model}."
        echo "[nsys] stderr:"
        cat "${profile_dir}/nsys_stderr.txt" || true
        echo ""
        echo "[nsys] stdout:"
        tail -n 80 "${profile_dir}/nsys_stdout.txt" || true
    fi

    # If nsys left only a qdstrm/qdstream file, try manual import.
    if [ ! -f "${profile_base}.nsys-rep" ]; then
        echo "[nsys] ${profile_base}.nsys-rep not found. Looking for qdstrm/qdstream..."
        qd_file="$(find_qdstream_file "$profile_dir" || true)"

        if [ -n "$qd_file" ]; then
            echo "[nsys] Found raw stream: ${qd_file}"
            importer="$(find_qdstrm_importer || true)"

            if [ -n "$importer" ]; then
                echo "[nsys] Trying manual import with: ${importer}"

                set +e
                "$importer" \
                    --input-file "$qd_file" \
                    --output-file "${profile_base}.nsys-rep" \
                    > "${profile_dir}/qdstrm_import_stdout.txt" \
                    2> "${profile_dir}/qdstrm_import_stderr.txt"
                rc=$?
                set -e

                if [ "$rc" -ne 0 ]; then
                    echo "[nsys] WARNING: QdstrmImporter failed with exit code ${rc}."
                    echo "[nsys] Check: ${profile_dir}/qdstrm_import_stderr.txt"
                fi
            else
                echo "[nsys] WARNING: QdstrmImporter not found."
            fi
        else
            echo "[nsys] WARNING: No qdstrm/qdstream file found either."
        fi
    fi

    if [ ! -f "${profile_base}.nsys-rep" ]; then
        echo ""
        echo "[nsys] FAILED for ${model}: no .nsys-rep was produced."
        echo "[nsys] Useful diagnostics:"
        echo "       ls -lh ${profile_dir}"
        echo "       cat ${profile_dir}/nsys_stderr.txt"
        echo "       cat ${profile_dir}/qdstrm_import_stderr.txt"
        return 1
    fi

    echo ""
    echo "[nsys] Report created:"
    echo "       ${profile_base}.nsys-rep"

    echo ""
    echo "[nsys] Generating text stats..."
    set +e
    nsys stats \
        -r cudaapisum,gpukernsum,gputrace,osrtsum \
        "${profile_base}.nsys-rep" \
        > "${profile_dir}/nsys_stats.txt" \
        2> "${profile_dir}/nsys_stats_stderr.txt"
    rc=$?
    set -e

    if [ "$rc" -ne 0 ]; then
        echo "[nsys] WARNING: nsys stats failed for ${model}."
        echo "[nsys] The .nsys-rep exists, so you can still open it in Nsight Systems GUI."
        echo "[nsys] Check: ${profile_dir}/nsys_stats_stderr.txt"
    else
        echo "[nsys] Stats created:"
        echo "       ${profile_dir}/nsys_stats.txt"
    fi

    # Convenience copies with explicit backend/model names, while preserving the
    # protocol-compatible names nsys_benchmark.nsys-rep and nsys_stats.txt.
    cp -f "${profile_base}.nsys-rep" "${profile_dir}/nsys_ort_trt_${key}_${tag}.nsys-rep" 2>/dev/null || true
    cp -f "${profile_dir}/nsys_stats.txt" "${profile_dir}/nsys_ort_trt_${key}_${tag}_stats.txt" 2>/dev/null || true

    rm -rf "$nsys_tmp_dir" 2>/dev/null || true
    return 0
}

# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------

echo "=============================================="
echo " ORT + TensorRT Nsight Systems profiling"
echo " model-by-model version"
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
echo "Models         : ${NSYS_MODELS}"
echo "=============================================="

command -v nsys >/dev/null 2>&1 || die "nsys not found on PATH. Install/load Nsight Systems first."
echo "[check] Nsight Systems version:"
nsys --version || true

echo "[check] ONNX Runtime providers:"
python - <<'PY'
import onnxruntime as ort
providers = ort.get_available_providers()
print(providers)
if "TensorrtExecutionProvider" not in providers:
    raise SystemExit(
        "ERROR: TensorrtExecutionProvider is not available. "
        "Your ORT/TensorRT run will fail. Install/use onnxruntime-gpu with TensorRT libraries visible."
    )
PY

require_file_or_dir "$COCO_IMAGES_DIR" "COCO val2017 image directory"
require_file_or_dir "$ANN_FILE" "COCO annotation file"

FAILURES=0
MODEL_LIST="$(normalize_model_list "$NSYS_MODELS")"

for model in $MODEL_LIST; do
    if ! run_nsys_for_model "$model"; then
        FAILURES=$((FAILURES + 1))
    fi
done

echo ""
echo "=============================================="
echo " ORT + TensorRT model-by-model profiling done"
echo " Output root: ${OUTPUT_DIR}/${OWNER}"
echo " Failures   : ${FAILURES}"
echo "=============================================="

if [ "$FAILURES" -ne 0 ]; then
    exit 1
fi