#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python -m pip install --upgrade pip
python -m pip install -r "${SCRIPT_DIR}/requirements.txt"
python - <<'PY'
import torch
print('torch =', torch.__version__)
print('cuda =', torch.version.cuda)
print('cuda_available =', torch.cuda.is_available())
print('gpu =', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')
PY
