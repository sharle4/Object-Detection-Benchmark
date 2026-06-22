#!/usr/bin/env python3
"""Generate 3 consolidated figures for the merged profiling report.
All numbers are taken verbatim from the five source .tex reports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8.5,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#444444",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": False,
    "figure.dpi": 200,
})

OUT = "/home/claude/build/figs/"

# ----- consistent family palette -----
C = {
    "two":   "#3b6fb0",   # two-stage CNN
    "detr":  "#c0563b",   # DETR family
    "rtdetr":"#5a9367",   # RT-DETR
    "yolo":  "#d9a23b",   # YOLO synthetic (Jesus)
    "yolos": "#7d6699",   # YOLO-S end-to-end (Yassine)
}

# segment colours (shared semantics: first = backbone)
SEG = ["#2f4b7c", "#6a9bd1", "#e8a33d", "#b94b3c", "#9aa0a6"]

# =====================================================================
# FIGURE 1 : unified latency leaderboard
# =====================================================================
rows = [
    ("YOLOX-m",        21.8,  "yolo"),
    ("DAMO-YOLO-M",    25.3,  "yolo"),
    ("YOLOv7",         33.9,  "yolo"),
    ("YOLOX-l",        41.8,  "yolo"),
    ("YOLOv7-X",       60.7,  "yolo"),
    ("YOLOX-x",        75.6,  "yolo"),
    ("yolov5s",        13.10, "yolos"),
    ("yolov8s",        14.39, "yolos"),
    ("yolov10s",       15.84, "yolos"),
    ("yolov11s",       16.60, "yolos"),
    ("yolov9s",        26.04, "yolos"),
    ("RT-DETR R18",    24.50, "rtdetr"),
    ("RT-DETR R50",    57.39, "rtdetr"),
    ("RT-DETR R101",   90.09, "rtdetr"),
    ("DETR R50",       77.8,  "detr"),
    ("Cond. DETR",     82.7,  "detr"),
    ("DAB-DETR",       85.1,  "detr"),
    ("Deform. DETR",  263.3,  "detr"),
    ("Faster R-CNN R50",      48.95, "two"),
    ("Faster R-CNN R50 V2",   98.62, "two"),
    ("Mask R-CNN R50",        70.67, "two"),
]
rows.sort(key=lambda r: r[1])
names  = [r[0] for r in rows]
vals   = [r[1] for r in rows]
cols   = [C[r[2]] for r in rows]

fig, ax = plt.subplots(figsize=(3.4, 5.0))
y = np.arange(len(rows))
ax.barh(y, vals, color=cols, height=0.72, edgecolor="white", linewidth=0.4)
ax.set_yticks(y)
ax.set_yticklabels(names, fontsize=7.0)
ax.invert_yaxis()
ax.set_xlabel("reference latency per image (ms)", fontsize=8)
ax.set_xlim(0, 300)
for yi, v in zip(y, vals):
    ax.text(v + 3.5, yi, f"{v:.1f}", va="center", fontsize=6.3, color="#333333")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
leg = [
    Patch(fc=C["two"],    label="Two-stage CNN"),
    Patch(fc=C["detr"],   label="DETR family"),
    Patch(fc=C["rtdetr"], label="RT-DETR"),
    Patch(fc=C["yolo"],   label="YOLOX / DAMO / YOLOv7"),
    Patch(fc=C["yolos"],  label="YOLOv5-11s"),
]
ax.legend(handles=leg, fontsize=5.7, loc="upper right", frameon=False,
          handlelength=1.1, borderpad=0.2, labelspacing=0.25)
plt.tight_layout(pad=0.3)
plt.savefig(OUT + "fig1_leaderboard.pdf", bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 2 : per-model submodule decomposition (normalised %)  -- 2x2
# =====================================================================
def stacked(ax, models, data, seglabels, title, note=None):
    data = np.array(data, dtype=float)
    data = data / data.sum(axis=1, keepdims=True) * 100.0
    x = np.arange(len(models))
    bottom = np.zeros(len(models))
    for j in range(data.shape[1]):
        ax.bar(x, data[:, j], bottom=bottom, color=SEG[j], width=0.62,
               edgecolor="white", linewidth=0.4, label=seglabels[j])
        bottom += data[:, j]
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=6.6, rotation=18, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("% of latency", fontsize=7.5)
    ax.set_title(title, fontsize=8.5, pad=3)
    ax.tick_params(axis="y", labelsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5.8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), frameon=False,
              handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
    if note:
        ax.text(0.0, 1.02, note, transform=ax.transAxes, fontsize=5.5,
                color="#777777")

fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))

# two-stage : BB / FPN / RPN / RoI
stacked(axs[0, 0],
        ["Faster\nR50", "Faster\nR50 V2", "Mask\nR50"],
        [[49.8, 16.9, 19.6, 13.7],
         [34.2, 12.7, 24.7, 28.4],
         [42.4, 16.0, 19.0, 22.5]],
        ["Backbone", "FPN", "RPN", "RoI head"],
        "(a) Two-stage CNN")

# DETR : BB / Enc / Dec / Other
stacked(axs[0, 1],
        ["DETR", "Cond.", "DAB$^*$", "Deform."],
        [[70.6, 15.3, 10.4, 3.7],
         [64.9, 14.0, 12.7, 8.3],
         [67.7, 0.0, 0.0, 32.3],
         [44.8, 46.4, 7.5, 1.3]],
        ["Backbone", "Encoder", "Decoder", "Other"],
        "(b) DETR family")

# RT-DETR : BB / Enc / Dec / Post
stacked(axs[1, 0],
        ["R18", "R50", "R101"],
        [[26.0, 35.8, 33.5, 4.8],
         [40.1, 18.4, 38.6, 2.8],
         [51.2, 18.8, 27.7, 2.3]],
        ["Backbone", "Encoder", "Decoder", "Post-proc."],
        "(c) RT-DETR")

# YOLO-S : BB / Neck / Head / NMS
stacked(axs[1, 1],
        ["v5s", "v8s", "v9s", "v10s", "v11s"],
        [[6.18, 2.77, 2.95, 1.21],
         [5.16, 2.50, 2.73, 3.99],
         [12.27, 8.14, 3.08, 2.55],
         [6.67, 2.80, 2.93, 3.44],
         [6.96, 3.13, 2.89, 3.61]],
        ["Backbone", "Neck", "Head", "Post (NMS)"],
        "(d) YOLO-S")

plt.tight_layout(pad=0.6, h_pad=2.6, w_pad=2.0)
plt.savefig(OUT + "fig2_submodules.pdf", bbox_inches="tight")
plt.close()

# =====================================================================
# FIGURE 3 : backbone operation share (% of backbone CUDA time)
# =====================================================================
models = ["DETR\nR50", "RT-DETR\nR50", "YOLOX-m", "DAMO\nYOLO-M", "yolov8s"]
# Conv / Norm(BN|FrozenBN) / Activation / Other
data = np.array([
    [60.5, 27.8, 10.8, 0.9],
    [82.4,  0.0, 17.6, 0.0],
    [77.4, 14.0,  7.5, 1.1],
    [75.1, 14.8,  8.7, 1.4],
    [90.4,  0.2,  1.9, 7.5],
])
labels = ["Convolution", "Norm (BN/FrozenBN)", "Activation", "Other"]
fig, ax = plt.subplots(figsize=(3.4, 3.0))
x = np.arange(len(models))
bottom = np.zeros(len(models))
for j in range(data.shape[1]):
    ax.bar(x, data[:, j], bottom=bottom, color=SEG[j], width=0.6,
           edgecolor="white", linewidth=0.4, label=labels[j])
    if j == 1:  # annotate the normalisation chunk (the fusion target)
        for xi, (b, v) in enumerate(zip(bottom, data[:, j])):
            if v >= 8:
                ax.text(xi, b + v / 2, f"{v:.0f}", ha="center", va="center",
                        fontsize=6, color="white")
    bottom += data[:, j]
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=6.8)
ax.set_ylim(0, 100)
ax.set_ylabel("% of backbone CUDA time", fontsize=7.5)
ax.tick_params(axis="y", labelsize=6.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=6.0, ncol=2, loc="upper center",
          bbox_to_anchor=(0.5, -0.13), frameon=False,
          handlelength=1.0, columnspacing=1.0, handletextpad=0.4)
plt.tight_layout(pad=0.3)
plt.savefig(OUT + "fig3_backbone_ops.pdf", bbox_inches="tight")
plt.close()

print("figures written:")
import os
for f in sorted(os.listdir(OUT)):
    print("  ", f, os.path.getsize(OUT + f), "bytes")
