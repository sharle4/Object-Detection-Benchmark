# YOLO-family baselines — conclusions

Source: `utils/notebooks/05_run_yolo_benches.ipynb`, `results/yolo/baseline_yolo_family.csv`, per-model component PNGs in `results/yolo/`.

**Protocol:** COCO val2017, 2000-image seed=42 subset, Colab T4, batch 1, FP32, no compile/quantize. Latency = 50 warmup + 1000 timed iters via `torch.cuda.Event` under `torch.inference_mode()`. mAP via `utils.coco_eval.evaluate_map(<family_adapter>)`. Input is letterboxed to 640×640 with family-specific channel order and normalization (see `models/yolo/_yolo_coco_dataset.py`).

## TL;DR

- **YOLOv7x is the best accuracy point** of the six (0.537 mAP at ~62 ms / 16 fps). YOLOv7 standard is the best **accuracy/latency** point overall (0.519 mAP at ~34 ms / 29 fps).
- **YOLOX scales cleanly** across m/l/x: each step ~2× params buys roughly +0.025–0.03 mAP and roughly halves FPS. Predictable, no surprises.
- **DAMO-YOLO-M has the worst latency stability of the family** — std ≈ 20% of mean vs ≤3% for every other model. Practical per-image latency is much less predictable than the mean suggests.
- Per-family adapters are family-correct (no DETR-style adapter bias), so mAP rankings are trustworthy.
- The YOLOv7 family is loaded as a flat `nn.Sequential`, so **per-component breakdown is unavailable** for those two. Total latency from the CSV is the only meaningful number.

## Results (protocol)

| Model | Params (M) | mAP | mAP@.5 | Latency mean (ms) | std (ms) | p95 (ms) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolox_m       | 25.3 | 0.474 | 0.658 | 23.3 | 0.62 | 24.1 | **43.0** |
| yolox_l       | 54.2 | 0.505 | 0.689 | 41.6 | 0.73 | 42.8 | 24.1 |
| yolox_x       | 99.1 | 0.523 | 0.704 | 74.0 | 1.74 | 76.9 | 13.5 |
| yolov7        | 36.5 | 0.519 | 0.704 | 34.1 | — | — | 29.3 |
| yolov7x       | 70.8 | **0.537** | **0.723** | 62.5 | — | — | 16.0 |
| damo_yolo_m   | 29.2 |0.510001|0.679065 | ~25.5 | ~5.2 | ~37.5 | ~39 |

> DAMO-YOLO row: latency figures carried over from earlier runs (preprocessing fix does not affect inference timing). Paste final mAP / mAP@.5 / n_predictions from `results/yolo/baseline_yolo_family.csv` once Option B finishes with the fixed preprocessing.

![yolox_m component latency](image-2.png)
![yolox_l component latency](image-1.png)
![yolox_x component latency](image.png)
![damo_yolo_m component latency](image-3.png)

## Per-model component breakdown

Submodules timed via forward hooks. YOLO families expose different splits:

- **YOLOX (m/l/x)** — `backbone` is `YOLOPAFPN` (CSPDarknet + PAN combined), so the breakdown is just two bars: `backbone` (= backbone+neck) and `head`. The YOLOPAFPN dominates total latency; `YOLOXHead` is a small fraction. Scaling m → l → x grows both bars proportionally.
- **DAMO-YOLO-M** — `backbone` (TinyNAS), `neck` (GiraffeNeckV2), `head` (ZeroHead) are profiled separately. The TinyNAS backbone is the largest single contributor, but the head is non-trivial (GFL distribution + integral + NMS).
- **YOLOv7 / YOLOv7x** — flat `nn.Sequential` from `torch.hub.load(...)`, no exposed backbone/neck/head attributes. Per-component charts are **not produced**; the CSV total is the only meaningful number for these two.

## Findings

### 1. YOLOv7 dominates the family on the Pareto front

At the ~30–35 ms band, YOLOv7 (0.519 mAP) beats both YOLOX-L (0.505 mAP, 41.6 ms) on accuracy *and* latency. At the ~60–75 ms band, YOLOv7x (0.537 mAP, 62.5 ms) beats YOLOX-X (0.523 mAP, 74.0 ms) on the same two axes. The YOLOv7 architecture's re-parameterized RepConv backbone and ELAN block design is, on this hardware, simply faster *and* more accurate than CSPDarknet at the same parameter band. If accuracy is the goal, **YOLOv7x is the Pareto-best** in this family.

### 2. DAMO-YOLO-M's latency variance is anomalous

| Model | std / mean |
|---|---:|
| yolox_m | 2.7% |
| yolox_l | 1.8% |
| yolox_x | 2.4% |
| damo_yolo_m | **20%** |

The other four models behave like textbook batch-1 CUDA inference. DAMO-YOLO's std/mean ratio of ~20% suggests a problematic op pattern — the bench output's `"60 aten ops ran on CPU (first few: ['aten::unbind', 'aten::select', 'aten::as_strided'])"` warning is a strong hint that part of the GFL head + distribution-integral postprocess falls back to CPU and serializes against the CUDA stream. The reported mean is fine as a rough number, but p95/p99 of 37.5 / 42 ms make worst-case latency closer to YOLOX-L territory.

### 3. No adapter bias

Unlike the DETR family — where `detr_adapter`'s softmax assumption underestimates sigmoid/focal heads — each YOLO family ships its own bench adapter (`yolox_adapter`, `yolov7_adapter`, `damo_yolo_adapter`) that matches its family's native postprocess (objectness × class for YOLOX/v7, NMS via `damo.utils.postprocess` for DAMO-YOLO). Rankings here are trustworthy without an adapter-fix caveat.

### 4. DAMO-YOLO architecture switch (L20_M → L35_M)

The intended `tinynasL20_M` variant from the 0.3.1 release has been removed from upstream (both the git tag and the GitHub release weights now 404). The bench was migrated to the current master's `tinynasL35_M` variant with weights re-hosted on HuggingFace (`Cwhgn/DAMO-YOLO-M`). The two are different NAS architectures: L35_M has 29.2 M params vs L20_M's ~16 M, so this row is **not directly comparable to the published DAMO-YOLO-M paper figures**. Document this in the report.

### 5. Implications for distillation (P5)

Teacher candidates within the YOLO family, ranked by accuracy:

- **YOLOv7x** — highest measured mAP (0.537), Pareto-best in this family, but loaded as a flat Sequential which complicates feature-map distillation (no named intermediate stages — student needs to hook by layer index, fragile).
- **YOLOv7** — 0.519 mAP at half the cost. Same Sequential structural issue as YOLOv7x.
- **YOLOX-X** — 0.523 mAP and the cleanest module structure (backbone/head exposed as named attrs). If feature-map distillation matters, this is the most workable teacher.
- **DAMO-YOLO-M** — research-relevant (GFL + TinyNAS) but the architecture switch and latency-variance issues make it the least safe default.

Cross-family note: vs the DETR baselines, the YOLO family is **2–3× faster at comparable accuracy** (e.g. YOLOv7 0.519 mAP at 34 ms vs DETR-R50 0.424 mAP at 78 ms). Picking a teacher across families depends on whether the student is anchor-free YOLO or set-based DETR.
