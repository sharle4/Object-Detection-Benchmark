"""
visualize.py — Publication-Quality Chart Generation
=====================================================

Generates charts from benchmarking results for academic reports and
presentations. All charts use seaborn styling with a professional
color palette, high DPI (300), and tight layouts.

Charts Generated
----------------
1. **Stacked Latency Bar Chart**: Decomposes total inference time by
   sub-module (Backbone, FPN, RPN, RoI-Heads, Mask-Head) for each model.
2. **Backbone Operation Breakdown**: Grouped bars showing Conv2d vs
   BatchNorm2d vs ReLU time within each model's backbone.
3. **Latency Distribution**: Violin/box plot of the 1000-run latency
   distributions, comparing all models side-by-side.
4. **Comparison Summary Table**: Formatted table rendered as a figure.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ============================================================================
# Global Style Configuration
# ============================================================================

# Academic-friendly color palette — colorblind-safe and print-friendly.
PALETTE = {
    "Backbone": "#2196F3",        # Blue
    "FPN": "#4CAF50",             # Green
    "RPN": "#FF9800",             # Orange
    "RoI-Heads": "#F44336",       # Red
    "Mask-Head": "#9C27B0",       # Purple
    "Mask-Predictor": "#E91E63",  # Pink
}

BACKBONE_OP_PALETTE = {
    "Conv2d": "#1976D2",
    "BatchNorm2d": "#388E3C",
    "ReLU": "#F57C00",
}

# Apply global seaborn/matplotlib settings
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
})


# ============================================================================
# Chart 1: Stacked Latency Bar Chart
# ============================================================================


def plot_stacked_latency_bars(
    summary_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Generate a horizontal stacked bar chart of sub-module latencies.

    Each bar represents a model. Segments represent the CUDA time spent
    in each sub-module (Backbone, FPN, RPN, RoI-Heads, Mask-Head).

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary dataframe with columns like ``submodule_Backbone_ms``,
        ``submodule_FPN_ms``, etc.
    output_path : str
        Path to save the chart PNG.
    """
    # Extract sub-module columns
    submodule_cols = [c for c in summary_df.columns if c.startswith("submodule_")]
    if not submodule_cols:
        print("[visualize] WARNING: No sub-module data found. Skipping stacked bar.")
        return

    # Prepare data
    models = summary_df["model"].tolist()
    data = {}
    for col in submodule_cols:
        label = col.replace("submodule_", "").replace("_ms", "")
        data[label] = summary_df[col].fillna(0).tolist()

    fig, ax = plt.subplots(figsize=(12, max(4, len(models) * 1.5)))

    # Build stacked bars
    left = np.zeros(len(models))
    for label, values in data.items():
        color = PALETTE.get(label, "#757575")
        vals = np.array(values, dtype=float)
        ax.barh(models, vals, left=left, label=label, color=color, edgecolor="white",
                linewidth=0.5, height=0.6)
        left += vals

    ax.set_xlabel("CUDA Time (ms)", fontsize=12)
    ax.set_title("Inference Latency Decomposition by Sub-Module", fontsize=14, pad=15)
    ax.legend(
        title="Sub-Module",
        loc="upper right",
        framealpha=0.9,
        fontsize=10,
    )
    ax.invert_yaxis()  # First model on top

    # Add total time annotations
    for i, total in enumerate(left):
        ax.text(total + 0.5, i, f"{total:.1f} ms", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[visualize] Stacked latency chart saved: {output_path}")


# ============================================================================
# Chart 2: Backbone Operation Breakdown
# ============================================================================


def plot_backbone_op_breakdown(
    summary_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Generate a grouped bar chart of backbone operation types.

    Shows the time breakdown of Conv2d vs BatchNorm2d vs ReLU within
    the backbone for each model.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary dataframe with columns like ``op_Backbone::Conv2d_ms``.
    output_path : str
        Path to save the chart PNG.
    """
    op_cols = [c for c in summary_df.columns if c.startswith("op_Backbone::")]
    if not op_cols:
        print("[visualize] WARNING: No backbone op data found. Skipping.")
        return

    models = summary_df["model"].tolist()
    n_models = len(models)
    n_ops = len(op_cols)

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(n_models)
    width = 0.25

    for i, col in enumerate(op_cols):
        op_name = col.replace("op_Backbone::", "").replace("_ms", "")
        values = summary_df[col].fillna(0).tolist()
        color = BACKBONE_OP_PALETTE.get(op_name, "#757575")
        offset = (i - n_ops / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=op_name, color=color,
                      edgecolor="white", linewidth=0.5)

        # Value annotations
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.1,
                    f"{val:.2f}",
                    ha="center", va="bottom", fontsize=9,
                )

    ax.set_ylabel("CUDA Time (ms)", fontsize=12)
    ax.set_title("Backbone Operation Breakdown", fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend(title="Operation", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[visualize] Backbone op breakdown saved: {output_path}")


# ============================================================================
# Chart 3: Latency Distribution (Violin/Box Plot)
# ============================================================================


def plot_latency_distribution(
    latencies: Dict[str, np.ndarray],
    output_path: str,
) -> None:
    """Generate a violin plot of latency distributions across models.

    Overlays a box plot inside the violin to show median, quartiles,
    and outliers. This visualization reveals the shape of the latency
    distribution — whether it's symmetric, skewed, or multi-modal.

    Parameters
    ----------
    latencies : Dict[str, np.ndarray]
        Mapping from model name to latency array (ms).
    output_path : str
        Path to save the chart PNG.
    """
    if not latencies:
        print("[visualize] WARNING: No latency data. Skipping distribution plot.")
        return

    # Build long-form DataFrame for seaborn
    records = []
    for model_name, lats in latencies.items():
        for val in lats:
            records.append({"Model": model_name, "Latency (ms)": val})
    df = pd.DataFrame(records)

    fig, ax = plt.subplots(figsize=(12, 6))

    sns.violinplot(
        data=df, x="Model", y="Latency (ms)", ax=ax,
        inner="box",       # Show box plot inside violin
        palette="Set2",
        linewidth=1.2,
        cut=0,             # Don't extend beyond data range
        hue="Model",
        legend=False,
    )

    # Add individual model stats as text
    for i, (model_name, lats) in enumerate(latencies.items()):
        mean = np.mean(lats)
        std = np.std(lats)
        ax.text(
            i, ax.get_ylim()[1] * 0.98,
            f"μ={mean:.2f}\nσ={std:.2f}",
            ha="center", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

    ax.set_title(
        "Inference Latency Distribution (1000 iterations)",
        fontsize=14, pad=15,
    )
    ax.set_ylabel("Latency (ms)", fontsize=12)
    ax.set_xlabel("")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[visualize] Latency distribution saved: {output_path}")


# ============================================================================
# Chart 4: Comparison Summary Table
# ============================================================================


def plot_comparison_table(
    summary_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Render a comparison table as a matplotlib figure.

    Useful for embedding in reports and presentations where a rendered
    table is preferred over raw CSV data.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Summary dataframe with model metrics.
    output_path : str
        Path to save the table PNG.
    """
    # Select columns for the table
    display_cols = ["model", "params_m", "mAP", "mAP_50", "mean_latency_ms", "std_latency_ms", "p95_ms", "throughput_fps"]
    available_cols = [c for c in display_cols if c in summary_df.columns]
    table_df = summary_df[available_cols].copy()

    # Rename for display
    rename_map = {
        "model": "Model",
        "params_m": "Params (M)",
        "mAP": "mAP",
        "mAP_50": "mAP@.5",
        "mean_latency_ms": "Mean (ms)",
        "std_latency_ms": "Std (ms)",
        "p95_ms": "p95 (ms)",
        "throughput_fps": "FPS",
    }
    table_df = table_df.rename(columns=rename_map)

    # Format numbers
    for col in ["Mean (ms)", "Std (ms)", "p95 (ms)"]:
        if col in table_df.columns:
            table_df[col] = table_df[col].map(lambda x: f"{x:.3f}")
    if "Params (M)" in table_df.columns:
        table_df["Params (M)"] = table_df["Params (M)"].map(lambda x: f"{x:.1f}")
    for col in ["mAP", "mAP@.5"]:
        if col in table_df.columns:
            table_df[col] = table_df[col].map(lambda x: f"{x:.3f}" if pd.notnull(x) else "—")
    if "FPS" in table_df.columns:
        table_df["FPS"] = table_df["FPS"].map(lambda x: f"{x:.1f}")

    fig, ax = plt.subplots(figsize=(12, max(2, len(table_df) * 0.8 + 1.5)))
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        colLabels=table_df.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    # Style header
    for j in range(len(table_df.columns)):
        cell = table[0, j]
        cell.set_facecolor("#2196F3")
        cell.set_text_props(color="white", fontweight="bold")

    # Alternate row colors
    for i in range(len(table_df)):
        color = "#F5F5F5" if i % 2 == 0 else "white"
        for j in range(len(table_df.columns)):
            table[i + 1, j].set_facecolor(color)

    ax.set_title(
        "Benchmark Summary",
        fontsize=14, pad=20, fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"[visualize] Comparison table saved: {output_path}")


# ============================================================================
# Master Generation Function
# ============================================================================


def generate_all_charts(
    summary_csv: str,
    latencies: Dict[str, np.ndarray],
    output_dir: str,
) -> None:
    """Generate all charts from benchmark results.

    This is the main entry point called by ``benchmark.py`` after all
    models have been evaluated.

    Parameters
    ----------
    summary_csv : str
        Path to the summary CSV file.
    latencies : Dict[str, np.ndarray]
        Per-model latency arrays.
    output_dir : str
        Directory to save chart PNGs.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load summary data
    summary_df = pd.read_csv(summary_csv)

    print(f"[visualize] Generating charts in {output_dir}...")

    # Chart 1: Stacked latency bars
    plot_stacked_latency_bars(
        summary_df,
        os.path.join(output_dir, "stacked_latency.png"),
    )

    # Chart 2: Backbone operation breakdown
    plot_backbone_op_breakdown(
        summary_df,
        os.path.join(output_dir, "backbone_ops.png"),
    )

    # Chart 3: Latency distribution
    plot_latency_distribution(
        latencies,
        os.path.join(output_dir, "latency_distribution.png"),
    )

    # Chart 4: Summary table
    plot_comparison_table(
        summary_df,
        os.path.join(output_dir, "comparison_table.png"),
    )

    print(f"[visualize] All charts generated successfully.")
