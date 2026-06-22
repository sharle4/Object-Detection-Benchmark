# Validation report for the HF-only bundle

Environment used for this validation:

- `nvidia-smi`: not available in the sandbox.
- PyTorch is available, but no NVIDIA GPU is exposed here.
- Therefore the real T4/CUDA Event benchmark and Hugging Face model downloads
  were not executed in this sandbox. They must be run on Colab T4.

Checks executed successfully:

```bash
python -m compileall benchmark tests
python - <<'PY'
from importlib import import_module
models_setup = import_module("models.rt-detr.models_setup")
resolve_model_list = models_setup.resolve_model_list
get_all_model_names = models_setup.get_all_model_names
assert resolve_model_list('p6_hf') == ['rtdetr_hf_r18', 'rtdetr_hf_r50', 'rtdetr_hf_r101']
assert resolve_model_list('p6') == resolve_model_list('p6_hf')
assert resolve_model_list('hf') == resolve_model_list('p6_hf')
assert sorted(get_all_model_names()) == ['rtdetr_hf_r101', 'rtdetr_hf_r18', 'rtdetr_hf_r50']
PY
python -m utils.rt-detr.benchmark \
  --models smoke \
  --dry-run \
  --subset-size 4 \
  --warmup-iters 1 \
  --bench-iters 2 \
  --profile-wait-steps 0 \
  --profile-warmup-steps 1 \
  --profile-active-steps 1 \
  --skip-map \
  --output-dir ./output/rt-rt-detr_smoke \
  --zip-name smoke.zip
python -m utils.rt-detr.validate_protocol \
  --outputs ./output/rt-rt-detr_smoke \
  --owner P6 \
  --allow-dry-run \
  --models dummy_tiny \
  --report ./output/rt-rt-detr_smoke/validation_report.txt
```

Results:

- Python syntax compilation: PASS.
- Public model registry is HF-only: PASS.
- No `mmcv`, `mmdet`, `mmengine`, or `openmim` dependency in `requirements.txt`: PASS.
- End-to-end dry-run pipeline: PASS.
- Required output layout validation on dry-run output: PASS.

Final run command for Colab T4:

```bash
export COCO_IMAGES_DIR=/content/coco/val2017
export COCO_ANN=/content/coco/annotations/instances_val2017.json
bash run_full_hf_on_t4.sh
```

The generated `output/rt-rt-detr_smoke/` directory is only a CPU smoke-test proof of file
creation and is not a scientific result. Submit only the T4 outputs generated
under `output/rt-detr/P6/`.
