"""
benchmark.py — Main Benchmarking Pipeline
==========================================

This is the CLI entry point for the object detection micro-benchmarking suite.
It orchestrates the full pipeline:

1. Load a representative image and move it to GPU.
2. For each model (Faster R-CNN R50, R101, Mask R-CNN R50):
   a. Build model with COCO-pretrained weights.
   b. Inject sub-module profiling hooks.
   c. Warmup (50 passes, no timing).
   d. CUDA Event benchmark (1000 passes) → mean ± std latency.
   e. torch.profiler pass (16 steps) → Chrome trace + TensorBoard.
   f. Print terminal summary with top-5 CUDA kernels.
   g. Cleanup hooks + free GPU memory.
3. Save consolidated CSV with all results.
4. Generate visualization charts.
5. Package all outputs into results.zip for Colab download.

Usage (in Colab)
----------------
.. code-block:: bash

    !python -m benchmark.benchmark

Usage (local)
-------------
.. code-block:: bash

    python -m benchmark.benchmark --output-dir ./outputs --bench-iters 1000
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
import zipfile
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from benchmark.dataset import get_image_info, load_representative_image
from benchmark.models_setup import (
    MODEL_REGISTRY,
    DetectionModelWrapper,
    build_model,
    get_all_model_names,
    inject_backbone_op_hooks,
)
from benchmark.profiler_utils import (
    create_profiler_context,
    extract_backbone_op_times,
    extract_submodule_times,
    extract_top_kernels,
    print_benchmark_summary,
    run_cuda_event_benchmark,
    warmup,
)
from benchmark.coco_eval import evaluate_map_torchvision


# ============================================================================
# Official mAP Scores (Hardcoded)
# ============================================================================

OFFICIAL_SCORES = {
    "faster_rcnn_r50": {"mAP": 0.370, "mAP_50": 0.584},
    "faster_rcnn_r101": {"mAP": 0.398, "mAP_50": 0.616},
    "mask_rcnn_r50": {"mAP": 0.382, "mAP_50": 0.588},
}


# ============================================================================
# CLI Argument Parsing
# ============================================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the benchmark pipeline.

    Returns
    -------
    argparse.Namespace
        Parsed arguments with the following fields:
        - ``image_path``: Path to representative image (or None for auto).
        - ``output_dir``: Base output directory.
        - ``models``: List of model short names to benchmark.
        - ``warmup_iters``: Number of warmup iterations.
        - ``bench_iters``: Number of timed iterations.
        - ``skip_profiler``: If True, skip torch.profiler pass.
        - ``skip_viz``: If True, skip chart generation.
        - ``no_zip``: If True, skip results.zip creation.
    """
    parser = argparse.ArgumentParser(
        description="Object Detection Micro-Benchmarking Suite",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m benchmark.benchmark                          # Full run\n"
            "  python -m benchmark.benchmark --models faster_rcnn_r50 # Single model\n"
            "  python -m benchmark.benchmark --bench-iters 100        # Quick test\n"
            "  python -m benchmark.benchmark --skip-profiler          # Timing only\n"
        ),
    )

    parser.add_argument(
        "--image-path",
        type=str,
        default=None,
        help="Path to representative image. Default: auto-download COCO 397133.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Base directory for all output files. Default: ./outputs",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help=(
            "Comma-separated list of model names to benchmark. "
            f"Options: {', '.join(get_all_model_names())}, all. Default: all"
        ),
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=50,
        help="Number of warmup iterations (default: 50).",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=1000,
        help="Number of timed iterations for CUDA Event benchmark (default: 1000).",
    )
    parser.add_argument(
        "--skip-profiler",
        action="store_true",
        help="Skip the torch.profiler pass (only run CUDA Event timing).",
    )
    parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip chart generation.",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Do not create results.zip at the end.",
    )
    parser.add_argument(
        "--eval-map",
        action="store_true",
        help="Run real COCO evaluation to calculate mAP and mAP@.5.",
    )
    parser.add_argument(
        "--coco-subset",
        type=int,
        default=500,
        help="Number of COCO validation images to evaluate on (default: 500).",
    )

    return parser.parse_args()


# ============================================================================
# Pipeline Helpers
# ============================================================================


def _resolve_model_list(models_arg: str) -> List[str]:
    """Resolve the ``--models`` CLI argument into a list of model names.

    Parameters
    ----------
    models_arg : str
        Either ``"all"`` or a comma-separated list of model short names.

    Returns
    -------
    List[str]
        Validated list of model short names.

    Raises
    ------
    ValueError
        If any model name is not recognized.
    """
    if models_arg.strip().lower() == "all":
        return get_all_model_names()

    names = [n.strip() for n in models_arg.split(",")]
    valid_names = set(get_all_model_names())
    for name in names:
        if name not in valid_names:
            raise ValueError(
                f"Unknown model '{name}'. "
                f"Valid options: {', '.join(sorted(valid_names))}"
            )
    return names


def _save_latency_csv(
    all_latencies: Dict[str, np.ndarray],
    output_dir: str,
) -> str:
    """Save per-iteration latencies to a CSV file.

    Parameters
    ----------
    all_latencies : Dict[str, np.ndarray]
        Mapping from model name to array of latencies (ms).
    output_dir : str
        Output directory.

    Returns
    -------
    str
        Path to the saved CSV file.
    """
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "latencies.csv")

    # Find the maximum number of iterations across all models
    max_iters = max(len(v) for v in all_latencies.values())

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        # Header
        writer.writerow(["iteration"] + list(all_latencies.keys()))
        # Data rows
        for i in range(max_iters):
            row = [i]
            for model_name in all_latencies:
                lats = all_latencies[model_name]
                row.append(f"{lats[i]:.4f}" if i < len(lats) else "")
            writer.writerow(row)

    print(f"[benchmark] Latencies saved to {csv_path}")
    return csv_path


def _save_summary_csv(
    summary_rows: List[Dict[str, Any]],
    output_dir: str,
) -> str:
    """Save a summary CSV with mean/std/sub-module times for all models.

    Parameters
    ----------
    summary_rows : List[Dict[str, Any]]
        List of dictionaries, one per model, with benchmark results.
    output_dir : str
        Output directory.

    Returns
    -------
    str
        Path to the saved CSV file.
    """
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "summary.csv")

    df = pd.DataFrame(summary_rows)
    df.to_csv(csv_path, index=False)
    print(f"[benchmark] Summary saved to {csv_path}")
    return csv_path


def _create_results_zip(output_dir: str) -> str:
    """Package all output files into a single ZIP archive.

    This is designed for Google Colab, where users need to download
    results easily via ``google.colab.files.download()``.

    Parameters
    ----------
    output_dir : str
        The output directory to zip.

    Returns
    -------
    str
        Path to the created ZIP file.
    """
    zip_path = os.path.join(output_dir, "results.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                if file == "results.zip":
                    continue  # Don't include the zip inside itself
                file_path = os.path.join(root, file)
                arcname = os.path.relpath(file_path, output_dir)
                zf.write(file_path, arcname)

    size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"[benchmark] Results packaged: {zip_path} ({size_mb:.1f} MB)")

    # Attempt Colab auto-download (silently skip if not in Colab)
    try:
        from google.colab import files  # type: ignore[import]
        import IPython
        if IPython.get_ipython() is not None:
            files.download(zip_path)
            print("[benchmark] Download triggered in Colab.")
        else:
            print("[benchmark] Running in Colab terminal — download the ZIP manually.")
    except ImportError:
        print("[benchmark] Not in Colab — download the ZIP manually.")
    except Exception as e:
        print(f"[benchmark] Auto-download failed: {e}. Please download the ZIP manually.")

    return zip_path


# ============================================================================
# Run Profiler Pass
# ============================================================================


def _run_profiler_pass(
    wrapper: DetectionModelWrapper,
    image: List[torch.Tensor],
    output_dir: str,
) -> Dict[str, Any]:
    """Run the torch.profiler pass for a single model.

    This runs a fixed number of profiling steps (default: 16 = 1 wait +
    5 warmup + 10 active) under ``torch.profiler.profile``. The results
    are exported as Chrome Tracing JSON and TensorBoard logs.

    After profiling, this function also injects fine-grained backbone
    operation hooks and runs a second short profiling pass to capture
    the Conv2d/BatchNorm/ReLU breakdown.

    Parameters
    ----------
    wrapper : DetectionModelWrapper
        The instrumented model wrapper.
    image : List[torch.Tensor]
        Input image on GPU.
    output_dir : str
        Base output directory for traces and logs.

    Returns
    -------
    Dict[str, Any]
        Dictionary containing:
        - ``submodule_times``: Per-sub-module CUDA times (ms).
        - ``top_kernels``: DataFrame of top-5 CUDA kernels.
        - ``backbone_op_times``: Backbone operation breakdown (ms).
    """
    # --- Pass 1: Sub-module profiling ---
    total_steps = 1 + 5 + 10  # wait + warmup + active
    prof = create_profiler_context(output_dir, wrapper.short_name)

    print(f"[benchmark] Running torch.profiler ({total_steps} steps)...")
    with torch.no_grad(), prof:
        for step in range(total_steps):
            _ = wrapper.model(image)
            prof.step()

    # Extract sub-module times and top kernels
    submodule_times = extract_submodule_times(prof, wrapper.submodule_labels)
    top_kernels = extract_top_kernels(prof, top_k=5)

    # --- Pass 2: Backbone operation breakdown ---
    # Inject finer-grained hooks into the backbone body
    backbone_handles, backbone_labels = inject_backbone_op_hooks(wrapper.model)

    bb_prof = create_profiler_context(
        output_dir, f"{wrapper.short_name}_backbone_ops"
    )
    bb_total_steps = 1 + 5 + 10
    print(f"[benchmark] Running backbone op profiling ({bb_total_steps} steps)...")
    with torch.no_grad(), bb_prof:
        for step in range(bb_total_steps):
            _ = wrapper.model(image)
            bb_prof.step()

    backbone_op_times = extract_backbone_op_times(bb_prof)

    # Clean up backbone hooks (sub-module hooks remain for potential reuse)
    for handle in backbone_handles:
        handle.remove()

    return {
        "submodule_times": submodule_times,
        "top_kernels": top_kernels,
        "backbone_op_times": backbone_op_times,
    }


# ============================================================================
# Main Pipeline
# ============================================================================


def main() -> None:
    """Execute the full benchmarking pipeline.

    This is the main entry point when running:
    ``python -m benchmark.benchmark``
    """
    args = parse_args()

    # ------------------------------------------------------------------
    # Step 0: Validate environment
    # ------------------------------------------------------------------
    print("=" * 70)
    print("  Object Detection Micro-Benchmarking Suite")
    print("=" * 70)

    if not torch.cuda.is_available():
        print(
            "\nERROR: CUDA is not available. This benchmark requires a GPU.\n"
            "In Google Colab: Runtime → Change runtime type → T4 GPU\n"
        )
        sys.exit(1)

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_mem = torch.cuda.get_device_properties(device).total_memory / (1024**3)
    print(f"\n  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    print(f"  PyTorch: {torch.__version__}")
    print(f"  CUDA: {torch.version.cuda}")
    print()

    # ------------------------------------------------------------------
    # Step 1: Load representative image
    # ------------------------------------------------------------------
    print("-" * 70)
    print("  Step 1: Loading representative image")
    print("-" * 70)
    image, orig_size = load_representative_image(
        image_path=args.image_path, device=device
    )
    print(f"  Image info:\n{get_image_info()}\n")

    # ------------------------------------------------------------------
    # Step 2: Resolve model list
    # ------------------------------------------------------------------
    model_names = _resolve_model_list(args.models)
    print(f"  Models to benchmark: {model_names}\n")

    # ------------------------------------------------------------------
    # Step 3: Run benchmarks
    # ------------------------------------------------------------------
    all_latencies: Dict[str, np.ndarray] = {}
    summary_rows: List[Dict[str, Any]] = []
    profiler_results: Dict[str, Dict[str, Any]] = {}

    for model_name in model_names:
        print("=" * 70)
        print(f"  Benchmarking: {model_name}")
        print("=" * 70)

        # --- Build model ---
        wrapper = build_model(model_name, device)
        params_m = sum(p.numel() for p in wrapper.model.parameters()) / 1e6
        print(f"  Model: {wrapper.name} ({params_m:.1f} M params)")
        print(f"  Sub-module hooks: {wrapper.submodule_labels}")

        # --- Warmup ---
        warmup(wrapper.model, image, n_iters=args.warmup_iters)

        # --- CUDA Event Benchmark ---
        latencies, mean_ms, std_ms, p95_ms = run_cuda_event_benchmark(
            wrapper.model, image, n_iters=args.bench_iters
        )
        all_latencies[wrapper.name] = latencies

        # --- Profiler Pass ---
        prof_result: Optional[Dict[str, Any]] = None
        if not args.skip_profiler:
            prof_result = _run_profiler_pass(wrapper, image, args.output_dir)
            profiler_results[wrapper.name] = prof_result

        # --- Print Summary ---
        print_benchmark_summary(
            model_name=wrapper.name,
            mean_ms=mean_ms,
            std_ms=std_ms,
            p95_ms=p95_ms,
            n_iters=args.bench_iters,
            params_m=params_m,
            submodule_times=(
                prof_result["submodule_times"] if prof_result else None
            ),
            top_kernels=(
                prof_result["top_kernels"] if prof_result else None
            ),
            backbone_op_times=(
                prof_result["backbone_op_times"] if prof_result else None
            ),
        )

        # --- Evaluation (mAP) ---
        if args.eval_map:
            print("\n" + "-" * 70)
            print(f"  Evaluating mAP: {wrapper.name}")
            print("-" * 70)
            scores = evaluate_map_torchvision(
                model=wrapper.model, 
                n_images=args.coco_subset, 
                device=device
            )
        else:
            scores = OFFICIAL_SCORES.get(wrapper.short_name, {"mAP": None, "mAP_50": None})

        # --- Build summary row ---
        row: Dict[str, Any] = {
            "model": wrapper.name,
            "short_name": wrapper.short_name,
            "paradigm": wrapper.paradigm,
            "has_mask_head": wrapper.has_mask_head,
            "params_m": params_m,
            "mAP": scores["mAP"],
            "mAP_50": scores["mAP_50"],
            "mean_latency_ms": mean_ms,
            "std_latency_ms": std_ms,
            "p95_ms": p95_ms,
            "throughput_fps": 1000.0 / mean_ms,
            "bench_iters": args.bench_iters,
            "warmup_iters": args.warmup_iters,
            "gpu": gpu_name,
        }
        # Add sub-module times if available
        if prof_result and prof_result["submodule_times"]:
            for label, time_ms in prof_result["submodule_times"].items():
                row[f"submodule_{label}_ms"] = time_ms
        if prof_result and prof_result["backbone_op_times"]:
            for label, time_ms in prof_result["backbone_op_times"].items():
                row[f"op_{label}_ms"] = time_ms

        summary_rows.append(row)

        # --- Cleanup ---
        print(f"[benchmark] Cleaning up {wrapper.name}...")
        wrapper.cleanup()

    # ------------------------------------------------------------------
    # Step 4: Save results
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  Saving Results")
    print("=" * 70)

    _save_latency_csv(all_latencies, args.output_dir)
    _save_summary_csv(summary_rows, args.output_dir)

    # ------------------------------------------------------------------
    # Step 5: Generate visualizations
    # ------------------------------------------------------------------
    if not args.skip_viz and profiler_results:
        print("\n" + "-" * 70)
        print("  Generating Visualizations")
        print("-" * 70)
        try:
            from benchmark.visualize import generate_all_charts

            charts_dir = os.path.join(args.output_dir, "charts")
            generate_all_charts(
                summary_csv=os.path.join(args.output_dir, "results", "summary.csv"),
                latencies=all_latencies,
                output_dir=charts_dir,
            )
        except Exception as exc:
            print(f"[benchmark] WARNING: Chart generation failed: {exc}")
            print("[benchmark] You can run visualize.py manually later.")

    # ------------------------------------------------------------------
    # Step 6: Package results
    # ------------------------------------------------------------------
    if not args.no_zip:
        print("\n" + "-" * 70)
        print("  Packaging Results")
        print("-" * 70)
        _create_results_zip(args.output_dir)

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  ALL BENCHMARKS COMPLETE")
    print("=" * 70)
    print(f"\n  {'Model':<30} {'Mean (ms)':>12} {'Std (ms)':>12} {'FPS':>8}")
    print(f"  {'-'*30} {'-'*12} {'-'*12} {'-'*8}")
    for row in summary_rows:
        print(
            f"  {row['model']:<30} "
            f"{row['mean_latency_ms']:>12.3f} "
            f"{row['std_latency_ms']:>12.3f} "
            f"{row['throughput_fps']:>8.1f}"
        )
    print()


if __name__ == "__main__":
    main()
