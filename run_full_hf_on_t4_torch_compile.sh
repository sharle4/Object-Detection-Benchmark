#!/usr/bin/env bash
set -euo pipefail
: "${COCO_IMAGES_DIR:?Set COCO_IMAGES_DIR=/path/to/coco/val2017}"
: "${COCO_ANN:?Set COCO_ANN=/path/to/coco/annotations/instances_val2017.json}"
python -m benchmark.benchmark \
  --models p6_hf \
  --coco-images-dir "$COCO_IMAGES_DIR" \
  --ann-file "$COCO_ANN" \
  --subset-size 2000 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 50 \
  --bench-iters 1000 \
  --map-max-images 2000 \
  --torch-compile \
  --compile-mode reduce-overhead \


python -m benchmark.validate_protocol --outputs ./outputs --owner P6 --strict --models rtdetr_hf_r18,rtdetr_hf_r50,rtdetr_hf_r101
