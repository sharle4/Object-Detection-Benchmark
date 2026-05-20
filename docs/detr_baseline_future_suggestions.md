# DETR-family baselines — caveats & future suggestions

Companion to [detr_baseline_conclusions.md](detr_baseline_conclusions.md). Everything here is what *isn't* yet settled by the current results — the limits of the current run and what to do about them.

## Caveats & limitations

- **2000-image subset, not full 5000-image val2017.** mAP differences below ~0.01 are noise-floor — don't over-interpret tiny gaps (e.g., Conditional-DETR vs DAB-DETR at 0.385 vs 0.398).
- **FP32, no compile, no AMP.** All numbers roughly halve under FP16/AMP; the protocol intentionally avoids those for cross-team comparability.
- **T4-specific.** Latency rankings transfer broadly to other GPUs but absolute fps does not; on V100/A100 the deformable kernel matters less because the fallback is also faster.
- **Adapter bias** — applies to ~3 of the 5 models (Deformable, DAB, DN). Numbers from those rows should be treated as lower bounds until the adapter is patched.
- **DN-DETR unmeasured** — vendor submodule wasn't fetched in the shallow clone and no checkpoint on disk. Skipped gracefully; everything else unaffected.

## Suggested next steps

### Short-term (unblock current results)

1. **Push `82bf040`** (DN-DETR vendor import fix) and place the official DN-DETR-R50 checkpoint at `models/detr/dn_detr_r50/checkpoints/checkpoint.pth`, then rerun Option B to add the DN-DETR row to the CSV.
2. **Patch `detr_adapter`** in `utils/notebooks/03_coco_eval.ipynb` to use each model's own postprocessor or a sigmoid-topk path. Add a regression check against paper figures (±0.005 tolerance) for the three affected models. Re-run the bench afterward; expect Deformable, DAB, and DN to gain ~0.02–0.04 mAP.
3. **Document the kernel-accelerated Deformable-DETR latency** alongside the protocol number (per the "report both" decision) — either as an extra column in the CSV or as a footnote/annotation next to the Deformable row in the conclusions doc.

### Medium-term (sharpen the picture)

4. **Re-decide on the distillation teacher** with the corrected mAP numbers and the DN-DETR row in hand. Default recommendation stays DETR-R50 unless kernel-compiled Deformable-DETR is clearly Pareto-better after the adapter fix.
5. **Rerun on the full 5000-image val2017** for the final teacher candidate(s). Cheap once the harness is settled; removes the subset-noise caveat for the headline mAP.
6. **Add an FP16/AMP variant of the protocol** as a *secondary* benchmark (keep FP32 as the official one for cross-team comparability). This gives a realistic deployment number to cite alongside the protocol number, mirroring the protocol-vs-kernel pattern already used for Deformable-DETR.

### Long-term (distillation work proper)

7. **Spec the distillation setup**: teacher choice, student backbone (ResNet-18 / -34 / mobile?), loss formulation (logits + box + Hungarian-matched feature distillation?), training schedule. Land the spec under `docs/superpowers/specs/` before writing code, per the project workflow.
8. **Evaluate the distilled student** with the same harness so the comparison against the teacher is apples-to-apples. The current `_bench_common.run_bench` already takes a `(name, load_model)` pair, so adding a `student_distilled_r18` row should be a one-liner once the model exists.

## Open questions worth flagging to the team

- Should the team **adopt `ninja`** into the shared pinned deps once the adapter is fixed, so the CSV's Deformable-DETR latency reflects the realistic deployment number? The "report both" workaround is fine for now but adds maintenance.
- Is the **2000-image subset** the right standing protocol, or should the final report use the full val2017 set for the headline numbers and keep the subset only for development iteration?
- Cross-team comparison (vs EfficientDet, YOLO, RT-DETR, etc.) — when and how should that table be assembled, and who owns merging the per-person CSVs?
