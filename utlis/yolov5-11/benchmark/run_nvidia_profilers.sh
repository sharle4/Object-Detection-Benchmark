#!/usr/bin/env bash
# =============================================================================
# Wrap a single-config YOLO inference run under nsys / ncu and dump traces.
#
# Usage:
#   ./run_nvidia_profilers.sh <model_name> <stack> <precision> [iters]
#
# Examples:
#   ./run_nvidia_profilers.sh yolov8m eager fp16 200
#   ./run_nvidia_profilers.sh yolov10m TensorRT fp16 200
#
# Output:
#   results/<model_name>/nsys_<stack>_<precision>.nsys-rep
#   results/<model_name>/ncu_<stack>_<precision>.ncu-rep
#
# Requirements: nsys + ncu in PATH (CUDA toolkit 12.x). On Kaggle/Colab T4
# these ship with the runtime; locally you may need to install Nsight
# Systems and Nsight Compute separately.
# =============================================================================

set -euo pipefail

MODEL="${1:?usage: $0 <model> <stack> <precision> [iters]}"
STACK="${2:?usage: $0 <model> <stack> <precision> [iters]}"
PREC="${3:?usage: $0 <model> <stack> <precision> [iters]}"
ITERS="${4:-200}"

OUT_DIR="results/${MODEL}"
mkdir -p "${OUT_DIR}"

NSYS_OUT="${OUT_DIR}/nsys_${STACK}_${PREC}"
NCU_OUT="${OUT_DIR}/ncu_${STACK}_${PREC}.ncu-rep"

# -----------------------------------------------------------------------------
# Inline Python launcher — picks one config and runs `iters` forward passes.
# -----------------------------------------------------------------------------
read -r -d '' PY <<'PYEOF' || true
import sys
from yolo.benchmark import YOLO_MODELS, bench_one_config, _resolve_out_dir
from pathlib import Path

model, stack, prec, iters = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
cfg = {
    "img_size": 640, "batch_size": 1,
    "warmup_iters": 20, "bench_iters": iters,
}
out_dir = _resolve_out_dir(None)
bench_one_config(model, YOLO_MODELS[model]["weights"], prec, stack, cfg, out_dir)
PYEOF

PY_CMD=(python -c "$PY" "$MODEL" "$STACK" "$PREC" "$ITERS")

echo "=============================================================="
echo " nsys profile  ->  ${NSYS_OUT}.nsys-rep"
echo "=============================================================="
nsys profile \
    --trace=cuda,cudnn,cublas,nvtx,osrt \
    --sample=cpu \
    --output="${NSYS_OUT}" \
    --force-overwrite=true \
    --stats=true \
    "${PY_CMD[@]}"

echo
echo "=============================================================="
echo " ncu profile   ->  ${NCU_OUT}"
echo " (kernel-level metrics, slow — set ITERS low)"
echo "=============================================================="
ncu \
    --set full \
    --target-processes all \
    --launch-skip 50 \
    --launch-count 20 \
    --export "${NCU_OUT}" \
    --force-overwrite \
    "${PY_CMD[@]}"

echo
echo "Done. Open with:"
echo "  nsight-sys ${NSYS_OUT}.nsys-rep"
echo "  ncu-ui    ${NCU_OUT}"
