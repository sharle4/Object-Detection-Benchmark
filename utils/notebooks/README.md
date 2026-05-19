# utils/notebooks

Colab-runnable notebooks that build and export the team's shared benchmarking utilities.

## Workflow

1. Open `00_setup_colab.ipynb` in Colab. Paste the GitLab repo URL in the config cell. Run all cells.
2. Open any of `01_loop_bench.ipynb`, `02_coco_loader.ipynb`, `03_coco_eval.ipynb` (any order; `03` calls `get_coco_val_subset` from `02` so 02's Export cell must run first).
3. Each notebook's Export cell (`%%writefile`) writes the canonical `.py` to `utils/`. After that, any teammate can `from utils.loop_bench import benchmark_inference` etc. anywhere in the repo.
4. Orchestration notebooks run the per-family bench scripts and aggregate results:
   - `04_run_detr_benches.ipynb` — runs `models/detr/<model>/bench.py` for the 5 DETR-family models, writes `results/distill/`.
   - `05_run_yolo_benches.ipynb` — runs `models/yolo/<model>/bench.py` for the 6 YOLO-family models (YOLOX-{m,l,x}, YOLOv7, YOLOv7-X, DAMO-YOLO-M), writes `results/yolo/`.

## Source-of-truth rule

**The notebooks are canonical.** The `.py` files under `utils/` are *generated artifacts*, **not tracked in git**. To change `benchmark_inference`, edit the `%%writefile` cell in `01_loop_bench.ipynb` and re-run it — commit only the notebook. The `.py` regenerates locally each time someone runs the notebook in Colab.

Never edit `utils/loop_bench.py` (or `coco_loader.py`, `coco_eval.py`) directly — your change will be silently overwritten next time someone re-runs the notebook.

**Bootstrap step:** before any script does `from utils.loop_bench import benchmark_inference`, the corresponding notebook's Export cell must have run at least once in the current Colab session to populate `utils/*.py`.

## Drive folder

```
/content/drive/MyDrive/dsai_coco/
├── val2017/
├── annotations/instances_val2017.json
└── .cache/
```

Everyone uses the same path. ~1.5 GB total; downloaded once per teammate.

## Pinned versions

```
torch==2.4.1
torchvision==0.19.1
transformers==4.46.3
timm==1.0.11
pycocotools==2.0.8
matplotlib==3.9.2
pandas==2.2.3
```

Colab pre-installs `torch`/`torchvision`. `00_setup_colab.ipynb` warns on mismatch.

## Troubleshooting

- **`FileNotFoundError` for COCO**: you skipped the download cell. Run cell 4 of `02_coco_loader.ipynb`.
- **`mean_ms` is 200ms+**: you forgot to call `.cuda()` on the model. Check `result["device"]`.
- **`mAP_50` is 0.0**: your adapter is returning zero predictions or wrong category IDs. Print one prediction dict and compare to the model's docs.
- **`ModuleNotFoundError: utils.loop_bench`**: you haven't run the relevant Export cell, or `PROJECT_ROOT` isn't on `sys.path`. Re-run `00_setup_colab.ipynb`'s clone cell.
