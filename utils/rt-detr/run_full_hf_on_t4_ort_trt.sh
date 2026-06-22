#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
: "${COCO_IMAGES_DIR:?Set COCO_IMAGES_DIR=/path/to/coco/val2017}"
: "${COCO_ANN:?Set COCO_ANN=/path/to/coco/annotations/instances_val2017.json}"

PRECISION="${PRECISION:-fp16}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/rt-detr}"
OWNER="${OWNER:-P6_ORT_TRT}"
ORT_ONNX_DIR="${ORT_ONNX_DIR:-./output/rt-detr/onnx_models}"
ORT_CACHE_DIR="${ORT_CACHE_DIR:-./output/rt-detr/ort_trt_cache}"

python -m utils.rt-detr.benchmark \
  --runtime ort_trt \
  --models p6_hf \
  --precision "${PRECISION}" \
  --coco-images-dir "${COCO_IMAGES_DIR}" \
  --ann-file "${COCO_ANN}" \
  --subset-size 2000 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 50 \
  --bench-iters 1000 \
  --map-max-images 2000 \
  --output-dir "${OUTPUT_DIR}" \
  --owner "${OWNER}" \
  --ort-onnx-dir "${ORT_ONNX_DIR}" \
  --ort-cache-dir "${ORT_CACHE_DIR}" \
  --no-zip

python -m utils.rt-detr.validate_protocol --outputs "${OUTPUT_DIR}" --owner "${OWNER}" --strict --models rtdetr_ort_trt_r18_${PRECISION},rtdetr_ort_trt_r50_${PRECISION},rtdetr_ort_trt_r101_${PRECISION}
