# Google Colab T4 instructions - HF-only version, using git clone

These instructions assume that you pushed the contents of this bundle to your
GitLab/GitHub repository.  Do not upload the zip to Colab; clone the repo.
Replace `REPO_URL` and `BRANCH` with your actual repository and branch.

## 0. Enable T4

Colab menu: `Runtime` -> `Change runtime type` -> `Hardware accelerator: T4 GPU`.

```python
!nvidia-smi
import torch
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
```

The GPU must be `Tesla T4` for the final protocol run.

## 1. Clone the repository

### Public or already-authenticated repo

```python
%cd /content
REPO_URL = 'https://github.com/<your-user>/<your-repo>.git'  # change this
BRANCH = 'hf-only'  # change this if needed
!rm -rf /content/DSAI_P6_HF_ONLY
!git clone -b {BRANCH} {REPO_URL} /content/DSAI_P6_HF_ONLY
%cd /content/DSAI_P6_HF_ONLY
!ls -lah
```

### Private GitLab repo with token

```python
import getpass
%cd /content
TOKEN = getpass.getpass('GitLab token: ')
REPO_HOST_PATH = 'gitlab.telecom-paris.fr/dsai/projects-2026/ProjectDSAI2026_2.git'  # change if needed
BRANCH = 'hf-only'  # change if needed
!rm -rf /content/DSAI_P6_HF_ONLY
!git clone -b {BRANCH} https://oauth2:{TOKEN}@{REPO_HOST_PATH} /content/DSAI_P6_HF_ONLY
%cd /content/DSAI_P6_HF_ONLY
!ls -lah
```

## 2. Install dependencies

No `mmcv`, no `mmdet`, no `openmim` are installed in this HF-only version.

```python
%cd /content/DSAI_P6_HF_ONLY
!bash setup_colab.sh
```

Verify imports:

```python
import torch, transformers, pycocotools
print('torch:', torch.__version__, 'cuda:', torch.version.cuda)
print('transformers:', transformers.__version__)
print('gpu:', torch.cuda.get_device_name(0))
```

## 3. Download COCO val2017 and annotations

```python
!mkdir -p /content/coco
%cd /content/coco
!wget -nc -q --show-progress http://images.cocodataset.org/zips/val2017.zip
!wget -nc -q --show-progress http://images.cocodataset.org/annotations/annotations_trainval2017.zip
!unzip -nq val2017.zip
!unzip -nq annotations_trainval2017.zip
!ls -lah /content/coco/val2017 | head
!ls -lah /content/coco/annotations/instances_val2017.json
%cd /content/DSAI_P6_HF_ONLY
```

## 4. Quick test before the final run

This test is only a functional check.  Do not submit it as final results.

```python
!python -m benchmark.benchmark \
  --models p6_hf \
  --coco-images-dir /content/coco/val2017 \
  --ann-file /content/coco/annotations/instances_val2017.json \
  --subset-size 20 \
  --subset-seed 42 \
  --batch-size 1 \
  --warmup-iters 2 \
  --bench-iters 5 \
  --profile-wait-steps 0 \
  --profile-warmup-steps 1 \
  --profile-active-steps 1 \
  --map-max-images 5 \
  --output-dir ./outputs_quick \
  --zip-name quick_hf.zip
```

## 5. Full HF-only protocol run on T4

This runs `rtdetr_hf_r18`, `rtdetr_hf_r50`, and `rtdetr_hf_r101`.

```python
%cd /content/DSAI_P6_HF_ONLY
!COCO_IMAGES_DIR=/content/coco/val2017 \
 COCO_ANN=/content/coco/annotations/instances_val2017.json \
 bash run_full_hf_on_t4.sh
```

## 6. Optional Nsight / py-spy profiling

```python
%cd /content/DSAI_P6_HF_ONLY
!which nsys || true
!which ncu || true
!which py-spy || python -m pip install py-spy

!COCO_IMAGES_DIR=/content/coco/val2017 \
 ANN_FILE=/content/coco/annotations/instances_val2017.json \
 MODELS=p6_hf \
 bash benchmark/run_nvidia_profilers.sh || true
```

## 7. Validate and download final zip

```python
%cd /content/DSAI_P6_HF_ONLY
!python -m benchmark.validate_protocol \
  --outputs ./outputs \
  --owner P6 \
  --strict \
  --models rtdetr_hf_r18,rtdetr_hf_r50,rtdetr_hf_r101 \
  --report ./outputs/P6/protocol_validation_report.txt
!cat ./outputs/P6/protocol_validation_report.txt

!rm -f /content/dsai_p6_hf_only_final_results.zip
!zip -r /content/dsai_p6_hf_only_final_results.zip outputs/P6 > /dev/null
from google.colab import files
files.download('/content/dsai_p6_hf_only_final_results.zip')
```

Expected per-model folders:

```text
outputs/P6/rtdetr_hf_r18/
outputs/P6/rtdetr_hf_r50/
outputs/P6/rtdetr_hf_r101/
```

Each model folder should contain `config.yaml`, `results/`, `traces/`,
`charts/`, and `nvidia_profiles/`.
