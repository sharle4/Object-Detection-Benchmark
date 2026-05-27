#!/usr/bin/env bash
set -euo pipefail

OWNER="${OWNER:-P6}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
MODELS="${MODELS:-p6_hf}"
COCO_IMAGES_DIR="${COCO_IMAGES_DIR:-}"
COCO_ROOT="${COCO_ROOT:-}"
ANN_FILE="${ANN_FILE:-}"
BENCH_ITERS="${BENCH_ITERS:-100}"
WARMUP_ITERS="${WARMUP_ITERS:-50}"

COMMON_ARGS=(--owner "$OWNER" --output-dir "$OUTPUT_DIR" --bench-iters "$BENCH_ITERS" --warmup-iters "$WARMUP_ITERS" --skip-profiler --skip-viz --skip-map --no-zip --subset-size 2000 --subset-seed 42 --batch-size 1 --map-max-images 2000)
if [[ -n "$COCO_IMAGES_DIR" ]]; then COMMON_ARGS+=(--coco-images-dir "$COCO_IMAGES_DIR"); fi
if [[ -n "$COCO_ROOT" ]]; then COMMON_ARGS+=(--coco-root "$COCO_ROOT"); fi
if [[ -n "$ANN_FILE" ]]; then COMMON_ARGS+=(--ann-file "$ANN_FILE"); fi

IFS=',' read -ra MODEL_ARRAY <<< "$MODELS"
if [[ "$MODELS" == "p6_hf" ]]; then MODEL_ARRAY=(rtdetr_hf_r18 rtdetr_hf_r50 rtdetr_hf_r101); fi
if [[ "$MODELS" == "p6" ]]; then MODEL_ARRAY=(rtdetr_hf_r18 rtdetr_hf_r50 rtdetr_hf_r101); fi

echo "NVIDIA profiling for models: ${MODEL_ARRAY[*]}"
for MODEL in "${MODEL_ARRAY[@]}"; do
  MODEL_DIR="$OUTPUT_DIR/$OWNER/$MODEL/nvidia_profiles"
  mkdir -p "$MODEL_DIR"
  echo "== $MODEL =="
  if command -v nsys >/dev/null 2>&1; then
    nsys profile \
      --trace=cuda,nvtx,osrt,cudnn \
      --cuda-memory-usage=true \
      --output="$MODEL_DIR/nsys_benchmark" \
      --force-overwrite=true \
      --stats=true \
      python -m benchmark.benchmark --models "$MODEL" "${COMMON_ARGS[@]}" \
      > "$MODEL_DIR/nsys_stdout.txt" 2> "$MODEL_DIR/nsys_stderr.txt" || true
    nsys stats "$MODEL_DIR/nsys_benchmark.nsys-rep" > "$MODEL_DIR/nsys_stats.txt" 2>&1 || true
  else
    echo "nsys not found in PATH" > "$MODEL_DIR/nsys_stats.txt"
  fi

  if command -v ncu >/dev/null 2>&1; then
    ncu --set full --target-processes all --launch-skip 10 --launch-count 50 \
      --output "$MODEL_DIR/ncu_benchmark" --force-overwrite \
      python -m benchmark.benchmark --models "$MODEL" "${COMMON_ARGS[@]}" \
      > "$MODEL_DIR/ncu_summary.txt" 2>&1 || true
  else
    echo "ncu not found in PATH" > "$MODEL_DIR/ncu_summary.txt"
  fi

  if command -v py-spy >/dev/null 2>&1; then
    py-spy record --output "$MODEL_DIR/pyspy_flamegraph.svg" --format speedscope --subprocesses -- \
      python -m benchmark.benchmark --models "$MODEL" "${COMMON_ARGS[@]}" \
      > "$MODEL_DIR/pyspy_stdout.txt" 2> "$MODEL_DIR/pyspy_stderr.txt" || true
  else
    echo "py-spy not found in PATH" > "$MODEL_DIR/pyspy_note.txt"
  fi
done
