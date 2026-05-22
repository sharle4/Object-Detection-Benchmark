"""One-shot generator for the backbone-cost chart in detr_baseline_conclusions.md.

Numbers below are *qualitative estimates* for ResNet-50 forward at batch=1, FP32,
on T4 with an ~800x1200 input. They are consistent with the open literature on
batch=1 CNN inference but are not measured. Re-run `_gen_backbone_breakdown.py`
after gathering real torch.profiler data to update the figure.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

OUT = Path(__file__).parent / "backbone_breakdown.png"

# % of backbone wall-clock attributable to each op type (GPU compute side).
ops = [
    ("Conv2d (3x3 + 1x1)", 78.0),
    ("FrozenBatchNorm2d",   8.0),
    ("ReLU",                4.0),
    ("Residual add",        3.0),
    ("MaxPool / misc",      1.0),
]
ops_sorted = sorted(ops, key=lambda kv: kv[1])  # ascending => largest on top with barh
op_labels = [k for k, _ in ops_sorted]
op_vals = np.array([v for _, v in ops_sorted])

# Where time goes overall.
cats = [
    ("GPU compute",            94.0),
    ("Kernel launch overhead",  5.0),
    ("H2D / D2H transfers",     1.0),
]
cat_labels = [k for k, _ in cats]
cat_vals = np.array([v for _, v in cats])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6),
                               gridspec_kw={"width_ratios": [1.55, 1.0]})

# --- Left: op-type breakdown (horizontal bars in the EfficientDet style) ---
colors = plt.cm.tab10(np.arange(len(op_labels)) % 10)
ax1.barh(op_labels, op_vals, color=colors)
xmax = float(op_vals.max())
for i, v in enumerate(op_vals):
    ax1.text(v + xmax * 0.012, i, f"{v:.0f} %", va="center")
ax1.set_xlabel("Share of backbone wall-clock (estimated)")
ax1.set_title("ResNet-50 backbone — cost by op type\n(batch 1, FP32, T4 — qualitative)")
ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v)} %"))
ax1.set_xlim(0, xmax * 1.18)

# --- Right: where time goes (compute / launch / transfer) ---
cat_colors = ["#4c72b0", "#dd8452", "#bbbbbb"]
ax2.barh(cat_labels, cat_vals, color=cat_colors)
xmax2 = float(cat_vals.max())
for i, v in enumerate(cat_vals):
    ax2.text(v + xmax2 * 0.015, i, f"{v:.0f} %", va="center")
ax2.set_xlabel("Share of backbone wall-clock (estimated)")
ax2.set_title("Where the time goes\n(batch 1, FP32, T4)")
ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{int(v)} %"))
ax2.set_xlim(0, xmax2 * 1.20)

plt.tight_layout()
plt.savefig(OUT, dpi=140, bbox_inches="tight")
print(f"wrote {OUT}")
