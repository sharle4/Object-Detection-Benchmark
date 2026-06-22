"""
Plotting helpers for the benchmark leaderboard.

Three views:
    plot_latency_bars         — p50 latency per (model, stack, precision)
    plot_latency_distribution — histogram of raw per-iteration timings
    plot_speedup              — speedup vs eager FP32 baseline
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _add_config_col(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["config"] = df["stack"].astype(str) + " | " + df["precision"].astype(str)
    return df


def plot_latency_bars(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
    gpu_label: str | None = None,
    img_size: int = 640,
) -> None:
    """Bar chart: median latency per (model, stack, precision)."""
    if "p50_ms" not in df.columns:
        print("[WARN] No p50_ms column to plot")
        return
    plot_df = _add_config_col(df.dropna(subset=["p50_ms"]))

    gpu_label = gpu_label or plot_df.get("gpu", pd.Series(["GPU"])).iloc[0]

    plt.figure(figsize=(14, 6))
    sns.barplot(data=plot_df, x="model", y="p50_ms", hue="config")
    plt.title(
        f"YOLO family — p50 latency @ batch=1, {img_size}x{img_size} ({gpu_label})"
    )
    plt.ylabel("p50 latency (ms)")
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="best", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_latency_distribution(
    model_name: str,
    stack: str,
    precision: str,
    raw_dir: str | Path = "./results/raw",
    save_path: str | Path | None = None,
) -> None:
    """Histogram of raw latency samples — useful to spot tail / spikes."""
    raw_file = Path(raw_dir) / f"{model_name}_{stack}_{precision}.json"
    if not raw_file.exists():
        print(f"[WARN] No raw data for {model_name} {stack} {precision} at {raw_file}")
        return

    with open(raw_file) as f:
        data = json.load(f)
    times = np.array(data["times_ms"])

    plt.figure(figsize=(10, 4))
    sns.histplot(times, bins=50, kde=True)
    plt.axvline(
        np.percentile(times, 50), color="g",
        label=f"p50={np.percentile(times, 50):.2f}",
    )
    plt.axvline(
        np.percentile(times, 99), color="r",
        label=f"p99={np.percentile(times, 99):.2f}",
    )
    plt.title(
        f"{model_name} | {stack} | {precision} — latency distribution (n={len(times)})"
    )
    plt.xlabel("Latency (ms)")
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_speedup(
    df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> None:
    """Speedup vs eager FP32 baseline (higher is better)."""
    if "speedup_vs_eager_fp32" not in df.columns:
        print("[WARN] No speedup_vs_eager_fp32 column to plot")
        return
    plot_df = _add_config_col(df.dropna(subset=["speedup_vs_eager_fp32"]))

    plt.figure(figsize=(14, 6))
    sns.barplot(data=plot_df, x="model", y="speedup_vs_eager_fp32", hue="config")
    plt.axhline(1.0, color="k", linestyle="--", alpha=0.5)
    plt.title("Speedup vs eager FP32 baseline (higher is better)")
    plt.ylabel("Speedup factor (×)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
