"""Chart generation for per-model and aggregate protocol outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_model_stacked_latency(submodules_csv: str, output_path: str, title: Optional[str] = None) -> None:
    df = pd.read_csv(submodules_csv)
    if df.empty:
        return
    labels = df["submodule"].astype(str).tolist() if "submodule" in df.columns else df["label"].astype(str).tolist()
    values = df["cuda_time_ms"].astype(float).to_numpy()
    fig, ax = plt.subplots(figsize=(9, 2.8))
    left = 0.0
    for label, value in zip(labels, values):
        ax.barh([0], [value], left=[left], label=label)
        if value > 0:
            ax.text(left + value / 2, 0, f"{label}\n{value:.1f} ms", ha="center", va="center", fontsize=8)
        left += float(value)
    ax.set_yticks([])
    ax.set_xlabel("CUDA time (ms), torch.profiler labeled ranges")
    ax.set_title(title or "Sub-module latency decomposition")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=max(1, min(5, len(labels))), fontsize=8)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_model_backbone_ops(backbone_ops_csv: str, output_path: str, title: Optional[str] = None) -> None:
    df = pd.read_csv(backbone_ops_csv)
    if df.empty:
        return
    if "operation" not in df.columns:
        return
    df = df.sort_values("cuda_time_ms", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(df["operation"].astype(str), df["cuda_time_ms"].astype(float))
    ax.set_ylabel("CUDA time (ms)")
    ax.set_title(title or "Backbone operation breakdown")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_aggregate_leaderboard(summary_csv: str, output_path: str) -> None:
    df = pd.read_csv(summary_csv)
    if df.empty:
        return
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9, max(3, len(df) * 0.6)))
    ax.barh(y, df["mean_cuda_latency_ms"].astype(float))
    ax.set_yticks(y)
    ax.set_yticklabels(df["short_name"].astype(str))
    ax.invert_yaxis()
    ax.set_xlabel("Mean CUDA latency (ms)")
    ax.set_title("P6 latency leaderboard")
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_model_charts(model_dir: str, model_name: str) -> None:
    root = Path(model_dir)
    results = root / "results"
    charts = root / "charts"
    sub = results / "submodules.csv"
    ops = results / "backbone_ops.csv"
    if sub.exists():
        plot_model_stacked_latency(str(sub), str(charts / "stacked_latency.png"), f"{model_name}: sub-modules")
    if ops.exists():
        plot_model_backbone_ops(str(ops), str(charts / "backbone_ops.png"), f"{model_name}: backbone ops")


def generate_aggregate_charts(owner_dir: str) -> None:
    root = Path(owner_dir)
    summary = root / "results" / "all_summary.csv"
    if summary.exists():
        plot_aggregate_leaderboard(str(summary), str(root / "results" / "leaderboard.png"))
