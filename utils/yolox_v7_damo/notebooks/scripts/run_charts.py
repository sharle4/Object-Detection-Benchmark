"""Chart generation from the protocol CSVs (notebook 05 chart blocks).

Pure plotting: reads the CSVs run_protocol.py / run_profiler.py wrote under
outputs/jesussebastian/<model>/results/ and renders the figures — NO timing, NO model
loading. Per model:
    charts/stacked_latency.png   <- submodules.csv + system_breakdown.csv + summary.csv
    charts/backbone_ops.png      <- backbone_ops.csv     (YOLOX/DAMO)
    charts/model_ops.png         <- model_ops.csv        (YOLOv7/v7x, flat nn.Sequential)
and the display-only per-component figure:
    results/yolo/<model>_component_latency.png  <- submodules.csv (backbone/neck/head)

Run AFTER run_protocol.py + run_profiler.py (it consumes their CSVs).

Run from the Colab project root:
    python utils/notebooks/scripts/run_charts.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless: save PNGs in the subprocess, never open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
OWNER = "jesussebastian"
RESULTS_DIR = PROJECT_ROOT / "results" / "yolox_v7_damo"
PROTOCOL_MODELS = ["yolox_m", "yolox_l", "yolox_x", "damo_yolo_m", "yolov7", "yolov7x"]


def _read_csv(path: Path):
    return pd.read_csv(path) if path.exists() else None


def _stacked_latency(NAME, OUT, mean_ms, sub_df, sys_df):
    """charts/stacked_latency.png — per-submodule stack + other_untagged + cpu_launch."""
    submodule_ms = {r["submodule"]: float(r["mean_ms"]) for _, r in sub_df.iterrows()
                    if r["submodule"] != "other_untagged"}
    other = next((float(r["mean_ms"]) for _, r in sub_df.iterrows()
                  if r["submodule"] == "other_untagged"), 0.0)
    cpu_launch_ms = 0.0
    if sys_df is not None:
        hit = sys_df[sys_df["component"] == "cpu_python_and_launch"]
        if len(hit):
            cpu_launch_ms = float(hit["ms"].iloc[0])

    fig, ax = plt.subplots(figsize=(5, 6))
    bottom = 0.0
    items = sorted(submodule_ms.items(), key=lambda kv: -kv[1])
    colors = plt.cm.tab10(np.arange(len(items)) % 10)
    for i, (lbl, val) in enumerate(items):
        ax.bar([NAME], [val], bottom=bottom, color=colors[i],
               label="{} ({:.1f} ms)".format(lbl, val), edgecolor="white", linewidth=0.5)
        if mean_ms and val / mean_ms > 0.04:
            ax.text(0, bottom + val / 2, lbl, ha="center", va="center",
                    fontsize=9, color="white")
        bottom += val
    if other > 0.05:
        ax.bar([NAME], [other], bottom=bottom, color="#cccccc",
               label="other_untagged ({:.1f} ms)".format(other),
               edgecolor="white", linewidth=0.5)
        bottom += other
    if cpu_launch_ms > 0.05:
        ax.bar([NAME], [cpu_launch_ms], bottom=bottom, color="#dd8452",
               label="cpu_launch ({:.1f} ms)".format(cpu_launch_ms),
               edgecolor="white", linewidth=0.5)
    ax.set_ylabel("Latency (ms / image)")
    ax.set_title("{}\nLatency per submodule (batch 1, FP32, T4)\nwall = {:.1f} ms"
                 .format(NAME, mean_ms))
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(OUT / "charts" / "stacked_latency.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("  wrote charts/stacked_latency.png")


def _ops_chart(NAME, OUT, mean_ms, sub_df):
    """charts/backbone_ops.png (or model_ops.png for flat global models)."""
    global_csv = OUT / "results" / "model_ops.csv"
    bb_csv = OUT / "results" / "backbone_ops.csv"
    used_global_fallback = global_csv.exists()
    ops_df = _read_csv(global_csv if used_global_fallback else bb_csv)
    if ops_df is None or not len(ops_df):
        print("  (no backbone_ops/model_ops.csv — skipping op chart)")
        return
    ops_png_name = "model_ops.png" if used_global_fallback else "backbone_ops.png"

    pairs = sorted(((str(r["op_type"]), float(r["mean_ms"])) for _, r in ops_df.iterrows()),
                   key=lambda kv: kv[1])
    bb_total = sum(v for _, v in pairs)
    sub_total = float(sub_df[sub_df["submodule"] != "other_untagged"]["mean_ms"].sum()) \
        if sub_df is not None else bb_total

    n_ops = len(pairs)
    fig_h = max(4.0, min(20.0, n_ops * 0.45 + 1.5))
    fig, ax = plt.subplots(figsize=(12, fig_h))
    vals = np.array([v for _, v in pairs])
    labels = [k for k, _ in pairs]
    colors = plt.cm.tab20(np.arange(n_ops) % 20)
    ax.barh(labels, vals, color=colors, edgecolor="white", linewidth=0.4)
    xmax = float(vals.max())
    for i, v in enumerate(vals):
        ax.text(v + xmax * 0.012, i,
                "{:.3f} ms  {:.1f}%".format(v, v / bb_total * 100 if bb_total else 0),
                va="center", fontsize=8)
    ax.set_xlabel("CUDA self-time per image (ms) -- torch.profiler")
    if used_global_fallback:
        ax.set_title("{} model — op breakdown (global, flat nn.Sequential)\n"
                     "ops total = {:.2f} ms  |  wall = {:.2f} ms"
                     .format(NAME, bb_total, mean_ms))
    else:
        ax.set_title("{} backbone -- fine-grained op breakdown (batch 1, FP32, T4)\n"
                     "backbone total = {:.2f} ms  |  wall = {:.2f} ms"
                     .format(NAME, sub_total, mean_ms))
    ax.set_xlim(0, xmax * 1.28)
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    plt.savefig(OUT / "charts" / ops_png_name, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote charts/{ops_png_name}")


def _component_latency(NAME, mean_ms, sub_df):
    """results/yolo/<model>_component_latency.png — display-only per-component bar
    (from submodules.csv; skipped for flat models with no backbone/neck/head split)."""
    comp = {r["submodule"]: float(r["mean_ms"]) for _, r in sub_df.iterrows()
            if r["submodule"] in ("backbone", "neck", "head")}
    if not comp:
        return
    labels = list(comp.keys())
    means = np.array([comp[l] for l in labels], dtype=float)
    other = max(mean_ms - means.sum(), 0.0)
    labels = labels + ["other/postproc"]
    means = np.append(means, other)
    order = np.argsort(means)
    labels = [labels[i] for i in order]
    means = means[order]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh(labels, means, color=plt.cm.tab10(np.arange(len(labels)) % 10))
    xmax = float(means.max())
    for i, mv in enumerate(means):
        ax.text(mv + xmax * 0.01, i, f"{mv:.1f} ms", va="center")
    ax.set_xlabel("Average Time per Image (ms)")
    ax.set_title(f"{NAME} - Inference Time (Batch size 1, 640x640)")
    ax.set_xlim(0, xmax * 1.18)
    plt.tight_layout()
    out = RESULTS_DIR / f"{NAME}_component_latency.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out.name}")


def run_one(NAME: str) -> None:
    print("\n========== " + NAME + " ==========")
    OUT = PROJECT_ROOT / "outputs" / OWNER / NAME
    (OUT / "charts").mkdir(parents=True, exist_ok=True)

    summ = _read_csv(OUT / "results" / "summary.csv")
    sub_df = _read_csv(OUT / "results" / "submodules.csv")
    sys_df = _read_csv(OUT / "results" / "system_breakdown.csv")
    if summ is None:
        print("  no summary.csv — run run_protocol.py first; skipping charts.")
        return
    mean_ms = float(summ["mean_ms"].iloc[0])

    if sub_df is not None and len(sub_df):
        _stacked_latency(NAME, OUT, mean_ms, sub_df, sys_df)
        _component_latency(NAME, mean_ms, sub_df)
    else:
        print("  no submodules.csv — skipping stacked/component charts.")
    _ops_chart(NAME, OUT, mean_ms, sub_df)


def main() -> int:
    print("=" * 72)
    print("RUN CHARTS — stacked_latency / backbone_ops / model_ops / component_latency")
    print("=" * 72)
    for name in PROTOCOL_MODELS:
        try:
            run_one(name)
        except Exception as e:  # noqa: BLE001
            print("SKIP {}: {}: {}".format(name, type(e).__name__, e))
    print("\nAll done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
