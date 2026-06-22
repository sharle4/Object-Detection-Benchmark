"""Validate that output folders follow the common protocol."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

REQUIRED_MODEL_FILES = [
    "config.yaml",
    "results/latencies.csv",
    "results/summary.csv",
    "results/submodules.csv",
    "results/backbone_ops.csv",
    "results/kernels.csv",
    "results/system_breakdown.csv",
    "traces/{model}_trace.json",
    "charts/stacked_latency.png",
    "charts/backbone_ops.png",
]

REQUIRED_AGG_FILES = [
    "results/leaderboard.csv",
    "results/all_summary.csv",
    "results/all_submodules.csv",
    "results/all_backbone_ops.csv",
    "results/all_kernels.csv",
    "results/all_system_breakdown.csv",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs", default="./output/rt-detr")
    p.add_argument("--owner", default="P6")
    p.add_argument("--models", default=None, help="Comma-separated model short names. Default: discover folders.")
    p.add_argument("--allow-dry-run", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--report", default=None)
    return p.parse_args()


def _check_file(path: Path, failures: List[str]) -> None:
    if not path.exists():
        failures.append(f"missing file: {path}")
    elif path.is_file() and path.stat().st_size == 0:
        failures.append(f"empty file: {path}")


def validate_model(model_dir: Path, strict: bool, allow_dry_run: bool) -> List[str]:
    failures: List[str] = []
    model = model_dir.name
    for rel in REQUIRED_MODEL_FILES:
        _check_file(model_dir / rel.format(model=model), failures)
    config_path = model_dir / "config.yaml"
    if config_path.exists():
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        proto = cfg.get("protocol", {})
        if proto.get("batch_size") != 1:
            failures.append(f"{model}: batch_size is not 1")
        if proto.get("warmup_iters") != 50 and strict:
            failures.append(f"{model}: warmup_iters is not 50")
        if proto.get("timed_iters") != 1000 and strict:
            failures.append(f"{model}: timed_iters is not 1000")
        if proto.get("subset_size") != 2000 and strict:
            failures.append(f"{model}: subset_size is not 2000")
        if proto.get("subset_seed") != 42 and strict:
            failures.append(f"{model}: subset_seed is not 42")
        if proto.get("dry_run") and not allow_dry_run:
            failures.append(f"{model}: dry_run output is not final protocol output")
        if not proto.get("postprocessing_included", False):
            failures.append(f"{model}: post-processing is not marked included")
    summary = model_dir / "results" / "summary.csv"
    if summary.exists():
        df = pd.read_csv(summary)
        for col in ["model", "short_name", "checkpoint", "mean_cuda_latency_ms", "std_cuda_latency_ms"]:
            if col not in df.columns:
                failures.append(f"{model}: summary missing {col}")
        if strict and "gpu" in df.columns and not df["gpu"].astype(str).str.contains("T4", case=False, na=False).any():
            failures.append(f"{model}: GPU is not T4 in summary")
    return failures


def main() -> None:
    args = parse_args()
    owner_dir = Path(args.outputs) / args.owner
    if args.models:
        model_dirs = [owner_dir / x.strip() for x in args.models.split(",") if x.strip()]
    else:
        model_dirs = [x for x in owner_dir.iterdir() if x.is_dir() and x.name != "results" and x.name != "shared"] if owner_dir.exists() else []
    failures: List[str] = []
    if not model_dirs:
        failures.append(f"no model dirs found under {owner_dir}")
    for model_dir in model_dirs:
        failures.extend(validate_model(model_dir, strict=args.strict, allow_dry_run=args.allow_dry_run))
    for rel in REQUIRED_AGG_FILES:
        _check_file(owner_dir / rel, failures)
    report_lines = ["DSAI protocol validation report", f"owner_dir={owner_dir}", f"models={[p.name for p in model_dirs]}"]
    if failures:
        report_lines.append("STATUS=FAIL")
        report_lines.extend(f"- {x}" for x in failures)
    else:
        report_lines.append("STATUS=PASS")
    report = "\n".join(report_lines) + "\n"
    print(report)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
