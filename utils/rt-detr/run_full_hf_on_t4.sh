#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"
: "${COCO_IMAGES_DIR:?Set COCO_IMAGES_DIR=/path/to/coco/val2017}"
: "${COCO_ANN:?Set COCO_ANN=/path/to/coco/annotations/instances_val2017.json}"
python -m utils.rt-detr.benchmark \
  --models p6_hf \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --subset-size 2000 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 50 \
  --bench-iters 1000 \
  --map-max-images 2000

python -m utils.rt-detr.validate_protocol --outputs ./output/rt-detr --owner P6 --strict --models rtdetr_hf_r18,rtdetr_hf_r50,rtdetr_hf_r101
