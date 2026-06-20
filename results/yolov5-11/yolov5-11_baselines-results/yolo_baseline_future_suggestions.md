# YOLO Family — Future Suggestions & Handoffs

**Owner:** P2 → P1 / P3 handoff
**Status at end of S3:** baseline + PTQ INT8 complete for 11 YOLO configs.

This file captures what P2 recommends doing next, what's already wired up
for the downstream sprints (S4 QAT, S5 TRT pipeline), and the lower-priority
ideas that didn't fit in the sprint.

---

## 1. Handoff to P3 — QAT (S4)

**Priority candidates for Quantization-Aware Training** (largest PTQ mAP drop
→ most to recover):

1. **YOLOv8m** — −1.3 mAP50-95 under PTQ INT8, 27 → 7 ms speedup. High volume
   in deployment scenarios, worth the QAT investment.
2. **YOLOv5m** — −1.3 mAP. Most "legacy" model in scope; QAT here lets us
   keep historical comparability with the 4.18× / −0.6 mAP YOLOv5-s reference
   from the 2024 GAIIS paper.
3. **YOLO11m** — −1.3 mAP, but strongest absolute mAP50-95 in the family
   (51.5). Recovering even half a point makes it the deployment default.
4. **YOLOv9-C** — −1.4 mAP, largest absolute drop. PGI + GELAN architecture
   may need per-layer calibration rather than QAT — flag for investigation.

**Skip from QAT (for now):** YOLOv10m. Drop is only −1.0 and it's already
the speed/mAP champion; effort better spent elsewhere.

**What P3 needs from this repo:**
- `optim/ptq/export_trt_int8.py` — produces both engine and `.cache` file.
- `optim/ptq/calibration_data/` — the 500-image COCO subset (seed=42 sample).
  Reusing the same calibration set lets us compare PTQ vs QAT cleanly.
- `results/<model>/bench_int8.json` — baseline numbers QAT must beat.

---

## 2. Handoff to P1 — TRT Pipeline (S5)

The INT8 engines produced in S3 are already in the format P1's NMS-on-GPU
pipeline expects. Key items to communicate:

- **Engine files:** `models/yolo/<name>/<name>.engine` (INT8 and FP16 variants).
- **Calibration cache:** the `.cache` file produced during INT8 export **must
  ship alongside the engine** for reproducibility. If the cache is lost, the
  engine has to be rebuilt from scratch with calibration data.
- **NMS-free models:** YOLOv10m exports without NMS — this is exactly what
  P1's GPU-side NMS replacement wants. Recommend YOLOv10m as the **primary
  S5 candidate**.
- **Input contract:** static shape, 1×3×640×640, FP16 input even for INT8
  engines (Ultralytics handles the cast).

---

## 3. Things we tried that didn't pay off

- **`torch.compile` mode=`reduce-overhead`** — uses CUDA Graphs, conflicts
  with Ultralytics anchor tensor caching in the YOLO head. Falls back to
  eager. Not worth fighting at batch=1.
- **`torch.compile` mode=`default`** at batch=1 — slower than eager FP32 on
  several models. Dispatch overhead not amortised. Re-evaluate if batch ≥ 8.
- **`torch.ao` dynamic INT8 on YOLO** — only targets `nn.Linear`, but YOLO
  is Conv2d-dominant. Gains are 1.3–1.8× vs eager FP32 — well below TRT.
  Kept as fallback path only.

---

## 4. Future work (out of P2 sprint scope)

### Short-term (next sprint cycle)

- **Batch > 1 sweep.** All numbers in this report are batch=1 (per protocol).
  INT8 tensor cores saturate better at batch=8/16; expected to widen the
  TRT INT8 vs FP16 gap further. Run the full matrix at batch ∈ {1, 4, 8, 16}
  for the top-3 models (v10m, v11m, v8m).
- **Per-layer mixed precision.** A handful of "sensitive" layers (first
  conv, detection head outputs) drive most of the INT8 mAP loss. Selectively
  keeping these in FP16 while quantizing the rest could close the −1.3 mAP
  gap without QAT. TRT supports this via `INetworkConfig::setFlag(kFP16)`
  with per-layer overrides.
- **Degradation-aware calibration.** The Karapetyan et al. (arXiv:2508.19600)
  approach uses mixed clean + synthetically degraded calibration images.
  Relevant if the real deployment includes blur/noise. Cheap to try —
  just changes the calibration loader.

### Medium-term

- **INT4 weight-only / FP8.** `torchao` 0.13+ supports both. FP8 is the
  natural next step on Hopper/Blackwell hardware; INT4 is a stretch goal for
  T4 (no native INT4 tensor core path).
- **Distillation from YOLO11x → YOLO11m.** P4's S4 territory but worth
  flagging — the 51.5 → 51.5+δ mAP recovery from teacher distillation
  stacks with INT8 PTQ.

### Long-term / nice-to-have

- **Real T4 vs synthetic batch=1 throughput discrepancy** — we measure pure
  GPU inference. P1's S5 end-to-end pipeline will surface preprocessing /
  NMS / postprocessing bottlenecks that aren't visible here.
- **Cross-GPU comparison.** Numbers in this report are T4-specific. Worth
  re-running the top configs on A100/L4 once we have access — INT8 Tensor
  Core saturation behaviour changes significantly across architectures.

---

## 5. Open questions

- **Why does YOLOv9-C lose the most mAP under PTQ INT8?** Likely the GELAN
  routing — multiple gradient paths increase activation range variance, which
  hurts entropy calibration. Worth a per-layer histogram dump before P3
  starts QAT on this model.
- **Is the 4.18× YOLOv5-s number in [Chen 2024] reproducible on YOLOv5m?**
  Our 2.7× on v5m suggests model size matters more than expected. Would be
  good to bench YOLOv5-n / -s too if we get spare T4 hours.

---

## 6. Files to keep / clean up

**Keep** (production artefacts):
- `models/yolo/*/bench_*.json` — final numbers, version-controlled.
- `optim/ptq/export_trt_int8.py`, `optim/ptq/quantize_torchao.py` — scripts.
- `optim/ptq/calibration_data/` — 500-image subset (seed-locked).
- `results/leaderboard.{csv,md}` — auto-updated by CI.
- `results/p2_yolo_ptq_recap.csv` — flat dump of all P2 numbers.

**Clean up** before MR:
- `results/raw/*.json` — full 1000-iter timing dumps. Useful for distribution
  plots but bulky. Keep for top-5 models, drop the rest.
- Cached `.onnx` and intermediate `.engine` files for non-final precisions.
