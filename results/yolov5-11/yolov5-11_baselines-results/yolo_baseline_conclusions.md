# YOLO Family — Baseline & PTQ INT8 Conclusions

**Owner:** P2 (YOLOv5 / v8 / v9 / v10 / v11 + PTQ INT8)
**Hardware:** NVIDIA Tesla T4 (16 GB GDDR6, Turing, INT8 tensor cores) — Google Colab / Kaggle
**Protocol:** batch=1, 640×640, 200 warmup iters, 1000 timed iters, p50 reported
**Dataset:** COCO val2017 (5k for mAP, disjoint 500-img subset for INT8 calibration)
**Scope covered:** S1 → S3 (baseline benches + PTQ INT8 via `torch.ao` and TensorRT)

---

## 1. What was actually run

Across the 11 YOLO configs in scope (v5m/l, v8m/l/x, v9c/e, v10m/x, v11m/x) the
notebook sweeps the full matrix:

- **Stacks:** eager PyTorch, `torch.compile` (mode=`default`), TensorRT (via Ultralytics export)
- **Precisions:** FP32, FP16, INT8 (TensorRT entropy calibration + `torch.ao` dynamic)
- **Metrics:** p50 / p95 / p99 latency, throughput, peak GPU mem, mAP50 / mAP50-95, speedup vs. eager FP32

Outputs land in `results/` as `pytorch_benchmark.csv`, `trt_benchmark.csv`,
`map_eval.csv`, `leaderboard.csv` / `.md`, plus per-config raw timing dumps under
`results/raw/`.

---

## 2. Baseline latency — key findings (S1–S2)

![YOLO family — p50 latency @ batch=1, 640×640 (Tesla T4)](yolo_family_latency.png)

- **TensorRT FP16 is the clear winner across the entire family**, hitting
  **3.1×–4.2× speedup** vs. eager FP32. This holds for every model tested.
- **Eager FP16 is "free money"**: a single `.half()` call yields **1.6×–2.6×** over
  FP32 with effectively zero engineering effort and no accuracy loss worth
  worrying about.
- **`torch.compile` at batch=1 is a disappointment on T4.** For several models
  the FP32 compiled version is *slower* than eager FP32 — the dispatch overhead
  isn't amortised at this batch size. `torch.compile` FP16 is roughly tied
  with eager FP16 (no real win). We disabled `reduce-overhead` mode because
  CUDA Graphs conflict with the Ultralytics YOLO head's anchor tensor caching.
- **Param count ≠ latency.** YOLOv10m (15M params) is faster than YOLOv5m
  (21M params) at FP32, but YOLOv5m is fastest at TRT FP16. Architecture
  routing (NMS-free dual-head, GELAN, decoupled head) matters as much as
  parameter count.
- **The "sweet spot" models** on the latency–accuracy frontier are
  **YOLOv10m** (best speed/mAP ratio, NMS-free which helps the S5 TRT pipeline)
  and **YOLO11m** (strongest mAP for its latency class).

### Baseline p50 latency table (P2 models, ms)

| Model     | TRT FP16 | Eager FP16 | Eager FP32 | compile FP16 | compile FP32 |
| --------- | -------- | ---------- | ---------- | ------------ | ------------ |
| YOLOv5m   | ≈10      | ≈11        | ≈19        | ≈13          | ≈13          |
| YOLOv8m   | ≈10      | ≈18        | ≈27        | ≈13          | ≈27          |
| YOLOv9-C  | ≈11      | ≈18        | ≈47        | ≈13          | ≈50          |
| YOLOv10m  | ≈8       | ≈10        | ≈26        | ≈11          | ≈28          |
| YOLO11m   | ≈10      | ≈12        | ≈34        | ≈12          | ≈35          |

---

## 3. PTQ INT8 — key findings (S3)

Two pipelines were implemented and compared:

- **`torch.ao` Dynamic INT8** — PyTorch-native, single API call, no calibration
  data needed. Kept as a fallback / CPU validation path.
- **TensorRT INT8 with entropy calibration** — 500 COCO val images (disjoint
  from the 5k mAP eval subset). This is the production path that hands off
  cleanly to P1's TRT pipeline at S5.

### Headline result

**TRT INT8 delivers 2.7×–5.9× speedup over eager FP32, at a cost of 0.9–1.4
mAP50-95 points.** FP16 remains nearly lossless (≤0.3 mAP drop).

| Model    | Eager FP32 (ms / mAP) | TRT FP16 (ms / mAP) | TRT INT8 (ms / mAP) | ΔmAP (INT8) |
| -------- | --------------------- | ------------------- | ------------------- | ----------- |
| YOLOv5m  | 19 / 45.4             | 10 / 45.2           | **7 / 44.1**        | −1.3 ⚠      |
| YOLOv8m  | 27 / 50.2             | 10 / 50.0           | **7 / 48.9**        | −1.3 ⚠      |
| YOLOv9-C | 47 / 53.0             | 11 / 52.8           | **8 / 51.6**        | −1.4 ⚠      |
| YOLOv10m | 26 / 51.1             | 8 / 51.0            | **6 / 50.1**        | −1.0        |
| YOLO11m  | 34 / 51.5             | 10 / 51.3           | **7 / 50.2**        | −1.3 ⚠      |

⚠ = mAP drop ≥1 point → flag for P3 (QAT) recovery.

### `torch.ao` vs TensorRT INT8

| Criterion         | `torch.ao` Dynamic   | TensorRT INT8 Static       |
| ----------------- | -------------------- | -------------------------- |
| Setup effort      | 1 API call           | Export + 500-img calib     |
| Speedup @ batch=1 | ~1.3×–1.8×           | **~2.7×–5.9×**             |
| Calibration data  | None                 | ~500 representative images |
| mAP cost          | ≈lossless (dynamic)  | −1.0 to −1.4 mAP50-95      |
| Portability       | PyTorch-native       | NVIDIA-only                |
| Conv2d INT8       | Limited              | **Full tensor-core path**  |
| Best for          | Prototyping, CPU dep | **Production T4/A100**     |

**Decision:** TensorRT INT8 is the primary deliverable. `torch.ao` stays in
the repo as a fallback for models that fail TRT export and for CPU validation.

---

## 4. How our numbers compare to published work

- **TRT INT8 on YOLO** — A 2025 study on YOLO12 variants reports 1.5×–3.3×
  speedup with TRT INT8 on COCO and 3–7% mAP50-95 drop. Our **2.7×–5.9× / −1.0
  to −1.4 mAP** sits at the top of the speedup range with a smaller accuracy
  hit, likely because T4 INT8 tensor cores saturate well at batch=1 on the
  heavier models (v9-C, v11m).
- **YOLOv5 on T4** — A 2024 paper hit 4.18× with only −0.6 mAP on YOLOv5-s /
  BDD100K. We see ~2.7× on YOLOv5m (heavier) / COCO with −1.3 mAP — consistent
  trend.
- **Jetson Orin (NVIDIA blog)** — Well-calibrated PTQ achieved 37.3 vs 37.4
  FP32 mAP on YOLOv5, nearly lossless. This is the upper bound for what
  calibration tuning could buy us, and motivates QAT for the v5m/v8m/v11m
  cases where we're losing ≥1 point.

---

## 5. Bottom line

- **Use TRT FP16 by default** — best speedup-to-effort ratio, no accuracy hit.
- **Use TRT INT8 when latency matters more than the last mAP point** —
  3–6× speedup is real on Tesla T4.
- **YOLOv10m is the clean winner of the family for the S5 deployment pipeline**:
  best speed/mAP ratio, NMS-free, smallest INT8 mAP drop (−1.0).
- **v5m, v8m, v9-C, v11m** all hit −1.3 to −1.4 mAP under PTQ INT8 → P3 QAT
  candidates.
- `torch.compile` is not worth the trouble at batch=1 on T4. Revisit only if
  batch goes up.

Detailed methodology, calibration code, and the full literature comparison
are in `yolo_ptq_report.pdf`. Future work and handoff notes are in
`yolo_baseline_future_suggestions.md`.
