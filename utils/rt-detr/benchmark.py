"""Main CLI for the DSAI P6 Hugging Face-only benchmark/profiling protocol."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import sys
import zipfile
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from .coco_eval import run_coco_map_evaluation, write_map_csv
from .dataset import (
    CocoSubsetLoader,
    ImageSample,
    load_single_image_fallback,
    make_dry_run_samples,
    materialize_coco_subset,
)
from .profiler_utils import (
    estimate_system_breakdown,
    extract_backbone_op_times,
    extract_labeled_times,
    extract_top_kernels,
    run_latency_benchmark,
    run_profiler_pass,
    warmup,
)
from .visualize import generate_aggregate_charts, generate_model_charts

_models_setup = import_module("models.rt-detr.models_setup")
build_model = _models_setup.build_model
inject_backbone_op_hooks = _models_setup.inject_backbone_op_hooks
resolve_model_list = _models_setup.resolve_model_list


class LazyCocoSampleSequence(Sequence[ImageSample]):
    def __init__(self, loader: CocoSubsetLoader, limit: Optional[int] = None) -> None:
        self.loader = loader
        self.limit = limit or len(loader)

    def __len__(self) -> int:
        return self.limit

    def __getitem__(self, index: int) -> ImageSample:
        if isinstance(index, slice):
            start, stop, step = index.indices(self.limit)
            return [self.loader.get(i) for i in range(start, stop, step)]  # type: ignore[return-value]
        return self.loader.get(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DSAI P6 Hugging Face-only COCO benchmark/profiling protocol")
    parser.add_argument("--owner", default="P6", help="Owner folder under output-dir (default: P6)")
    parser.add_argument("--models", default="p6_hf", help="Model group/name list: p6, p6_hf, hf, smoke, or comma list")
    parser.add_argument("--output-dir", default="./output/rt-detr", help="Base output directory")
    parser.add_argument("--coco-images-dir", default=None, help="Path to COCO val2017 image directory")
    parser.add_argument("--coco-root", default=None, help="Optional COCO root; val2017 is used if coco-images-dir is absent")
    parser.add_argument("--ann-file", default=None, help="Path to instances_val2017.json")
    parser.add_argument("--subset-size", type=int, default=2000, help="COCO subset size (protocol default: 2000)")
    parser.add_argument("--subset-seed", type=int, default=42, help="COCO subset RNG seed (protocol default: 42)")
    parser.add_argument("--subset-ids-file", default=None, help="Optional shared subset id file")
    parser.add_argument("--batch-size", type=int, default=1, help="Must remain 1 for protocol compliance")
    parser.add_argument(
        "--runtime",
        type=str,
        default="torch",
        choices=["torch", "ort_trt"],
        help=(
            "Runtime backend. torch = current Hugging Face/PyTorch path. "
            "ort_trt = exported ONNX graph executed with ONNX Runtime TensorRT Execution Provider."
        ),
    )
    parser.add_argument("--warmup-iters", type=int, default=50)
    parser.add_argument("--bench-iters", type=int, default=1000)
    parser.add_argument("--device", default="cuda", help="cuda or cpu. Protocol runs require cuda/T4.")
    parser.add_argument("--profile-wait-steps", type=int, default=1)
    parser.add_argument("--profile-warmup-steps", type=int, default=5)
    parser.add_argument("--profile-active-steps", type=int, default=10)
    parser.add_argument("--skip-profiler", action="store_true")
    parser.add_argument("--skip-viz", action="store_true")
    parser.add_argument("--skip-map", action="store_true", help="Skip COCO mAP evaluation")
    parser.add_argument("--map-max-images", type=int, default=2000)
    parser.add_argument("--allow-single-image-fallback", action="store_true", help="Smoke/demo only; not final protocol compliant")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only smoke test; not final protocol compliant")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--zip-name", default="dsai_p6_hf_only_results.zip")
    parser.add_argument("--precision", type=str, default="fp32", choices=["fp32", "amp_fp16", "fp16"], help=(
        "Inference precision. "
        "fp32 = baseline FP32. "
        "amp_fp16 = PyTorch AMP autocast with float16 on CUDA. "
        "fp16 = deployment FP16, currently used by ONNX Runtime TensorRT EP."
    ))
    parser.add_argument(
    "--torch-compile",
    action="store_true",
    help="Enable torch.compile for the model forward pass.",
    )
    parser.add_argument(
        "--compile-mode",
        type=str,
        default="reduce-overhead",
        choices=["default", "reduce-overhead", "max-autotune"],
        help=(
            "torch.compile mode. "
            "default = standard compilation; "
            "reduce-overhead = good for batch size 1 / launch overhead; "
            "max-autotune = slower compile, potentially faster inference."
        ))
    parser.add_argument("--ort-onnx-dir", default="./output/rt-detr/onnx_models", help="Directory for exported RT-DETR ONNX graphs")
    parser.add_argument("--ort-cache-dir", default="./output/rt-detr/ort_trt_cache", help="Directory for ORT TensorRT engine/timing caches")
    parser.add_argument("--ort-opset", type=int, default=18, help="ONNX opset used when auto-exporting RT-DETR")
    parser.add_argument("--ort-image-size", type=int, default=640, help="Static export size used by the RT-DETR image processor")
    parser.add_argument("--ort-no-auto-export", action="store_true", help="Require pre-exported ONNX files instead of exporting automatically")
    return parser.parse_args()


def _device_from_args(args: argparse.Namespace) -> torch.device:
    if args.dry_run:
        return torch.device("cpu")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment. Use --dry-run for smoke checks only.")
    if device.type != "cuda":
        raise RuntimeError("The professor protocol requires CUDA Event timing on a T4 GPU. Use --dry-run only for checks.")
    return device


def _resolve_coco_images_dir(args: argparse.Namespace) -> Optional[Path]:
    if args.coco_images_dir:
        return Path(args.coco_images_dir)
    if args.coco_root:
        candidate = Path(args.coco_root) / "val2017"
        return candidate
    return None


def _configure_runtime(args: argparse.Namespace) -> None:
    """Validate runtime-specific CLI combinations and expose ORT settings."""
    if args.runtime == "torch":
        if args.precision == "fp16":
            raise ValueError("Use --precision amp_fp16 for PyTorch mixed precision; --precision fp16 is reserved for deployment runtimes.")
        return

    if args.runtime == "ort_trt":
        if args.torch_compile:
            raise ValueError("--torch-compile cannot be combined with --runtime ort_trt.")
        if args.precision == "amp_fp16":
            raise ValueError("Use --precision fp16, not amp_fp16, for ONNX Runtime TensorRT EP FP16.")
        os.environ["DSAI_ORT_TRT_ONNX_DIR"] = str(args.ort_onnx_dir)
        os.environ["DSAI_ORT_TRT_CACHE_DIR"] = str(args.ort_cache_dir)
        os.environ["DSAI_ORT_TRT_OPSET"] = str(args.ort_opset)
        os.environ["DSAI_ORT_TRT_IMAGE_SIZE"] = str(args.ort_image_size)
        os.environ["DSAI_ORT_TRT_AUTO_EXPORT"] = "0" if args.ort_no_auto_export else "1"
        if not args.skip_profiler:
            print("[benchmark] ORT TensorRT runtime selected: disabling torch.profiler; use Nsight Systems for kernel/API attribution.")
            args.skip_profiler = True


def _map_model_names_for_runtime(model_names: List[str], runtime: str) -> List[str]:
    if runtime != "ort_trt":
        return model_names
    mapping = {
        "rtdetr_hf_r18": "rtdetr_ort_trt_r18",
        "rtdetr_hf_r50": "rtdetr_ort_trt_r50",
        "rtdetr_hf_r101": "rtdetr_ort_trt_r101",
        "rtdetr_ort_trt_r18": "rtdetr_ort_trt_r18",
        "rtdetr_ort_trt_r50": "rtdetr_ort_trt_r50",
        "rtdetr_ort_trt_r101": "rtdetr_ort_trt_r101",
    }
    unknown = [name for name in model_names if name not in mapping]
    if unknown:
        raise ValueError(f"--runtime ort_trt only supports RT-DETR HF R18/R50/R101. Unsupported: {unknown}")
    return [mapping[name] for name in model_names]


def _prepare_samples(args: argparse.Namespace, owner_dir: Path) -> Sequence[ImageSample]:
    sample_device = torch.device("cpu")
    if args.dry_run:
        return make_dry_run_samples(max(2, min(args.subset_size, 8)), sample_device)
    images_dir = _resolve_coco_images_dir(args)
    if args.ann_file and images_dir:
        subset_file = Path(args.subset_ids_file) if args.subset_ids_file else owner_dir / "shared" / f"coco_val2017_subset_seed{args.subset_seed}_{args.subset_size}.txt"
        records = materialize_coco_subset(
            annotation_file=args.ann_file,
            subset_ids_file=subset_file,
            subset_size=args.subset_size,
            seed=args.subset_seed,
        )
        if len(records) != args.subset_size:
            raise RuntimeError(f"Expected {args.subset_size} subset records, got {len(records)}")
        loader = CocoSubsetLoader(records, images_dir, sample_device)
        return LazyCocoSampleSequence(loader, limit=len(records))
    if args.allow_single_image_fallback:
        return [load_single_image_fallback(sample_device)]
    raise RuntimeError(
        "Missing COCO paths. Provide --coco-images-dir /path/to/val2017 and "
        "--ann-file /path/to/instances_val2017.json. The single-image fallback "
        "is only for smoke tests and must be explicitly enabled."
    )


def _environment_row(device: torch.device) -> Dict[str, Any]:
    gpu_name = "CPU"
    gpu_mem_gb = 0.0
    if device.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(device)
        gpu_mem_gb = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_runtime": str(torch.version.cuda),
        "gpu": gpu_name,
        "gpu_mem_gb": gpu_mem_gb,
    }


def _write_config(
    path: Path,
    args: argparse.Namespace,
    model_info: Dict[str, Any],
    env: Dict[str, Any],
    dry_run: bool,
) -> None:
    config = {
        "protocol": {
            "dataset": "COCO val2017",
            "subset_size": args.subset_size,
            "subset_seed": args.subset_seed,
            "batch_size": args.batch_size,
            "warmup_iters": args.warmup_iters,
            "timed_iters": args.bench_iters,
            "latency_timer": "torch.cuda.Event" if not dry_run else "CPU wall timer (dry-run only)",
            "gpu_required": "NVIDIA Tesla T4",
            "postprocessing_included": True,
            "nms_included_or_marked": True,
            "precision": args.precision,
            "runtime": args.runtime,
            "dry_run": bool(dry_run),
            "torch_compile": bool(args.torch_compile),
            "compile_mode": args.compile_mode,
            "ort_trt": {
                "onnx_dir": args.ort_onnx_dir,
                "cache_dir": args.ort_cache_dir,
                "opset": args.ort_opset,
                "image_size": args.ort_image_size,
                "auto_export": not bool(args.ort_no_auto_export),
            },
        },
        "model": model_info,
        "environment": env,
        "paths": {
            "coco_images_dir": args.coco_images_dir,
            "coco_root": args.coco_root,
            "ann_file": args.ann_file,
            "subset_ids_file": args.subset_ids_file,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def _save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _create_empty_nvidia_notes(model_dir: Path) -> None:
    ndir = model_dir / "nvidia_profiles"
    ndir.mkdir(parents=True, exist_ok=True)
    note = (
        "Run utils/rt-detr/run_nvidia_profilers.sh on the T4 machine to generate "
        "nsys_benchmark.nsys-rep, nsys_stats.txt, ncu_benchmark.ncu-rep and "
        "ncu_summary.txt. If those files are absent, system_breakdown.csv uses "
        "torch.profiler estimates only.\n"
    )
    for name in ["README_NVIDIA_PROFILES.txt", "nsys_stats.txt", "ncu_summary.txt"]:
        p = ndir / name
        if not p.exists():
            p.write_text(note, encoding="utf-8")


def _aggregate(owner_dir: Path, model_dirs: List[Path]) -> None:
    results_dir = owner_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "summary.csv": "all_summary.csv",
        "submodules.csv": "all_submodules.csv",
        "backbone_ops.csv": "all_backbone_ops.csv",
        "kernels.csv": "all_kernels.csv",
        "system_breakdown.csv": "all_system_breakdown.csv",
    }
    for local_name, global_name in mapping.items():
        frames: List[pd.DataFrame] = []
        for model_dir in model_dirs:
            f = model_dir / "results" / local_name
            if f.exists():
                frames.append(pd.read_csv(f))
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(results_dir / global_name, index=False)
    summary_path = results_dir / "all_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        sort_col = "mean_cuda_latency_ms"
        leaderboard_cols = [
            "rank",
            "short_name",
            "model",
            "checkpoint",
            "mean_cuda_latency_ms",
            "std_cuda_latency_ms",
            "throughput_fps_cuda",
            "mAP_50_95",
            "AP50",
        ]
        summary = summary.sort_values(sort_col, ascending=True).reset_index(drop=True)
        summary.insert(0, "rank", np.arange(1, len(summary) + 1))
        available = [c for c in leaderboard_cols if c in summary.columns]
        summary[available].to_csv(results_dir / "leaderboard.csv", index=False)


def _zip_dir(root_dir: Path, zip_path: Path) -> Path:
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in root_dir.rglob("*"):
            if path.is_file() and path.resolve() != zip_path.resolve():
                zf.write(path, path.relative_to(root_dir.parent))
    return zip_path


def run_one_model(
    model_name: str,
    args: argparse.Namespace,
    owner_dir: Path,
    samples: Sequence[ImageSample],
    device: torch.device,
    env: Dict[str, Any],
) -> Path:
    wrapper = build_model(model_name, device=device, precision=args.precision, torch_compile=args.torch_compile, compile_mode=args.compile_mode)
    model_dir = owner_dir / wrapper.short_name
    results_dir = model_dir / "results"
    (model_dir / "traces").mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    _create_empty_nvidia_notes(model_dir)

    model_info = {
        "name": wrapper.name,
        "short_name": wrapper.short_name,
        "family": wrapper.spec.family,
        "paradigm": wrapper.spec.paradigm,
        "checkpoint": wrapper.checkpoint,
        "has_nms": wrapper.spec.has_nms,
        "postprocess_included": wrapper.spec.postprocess_included,
        "submodule_labels": wrapper.submodule_labels,
        "missing_optional_hook_labels": wrapper.missing_hook_labels,
        "runtime": args.runtime,
        "onnx_path": getattr(wrapper, "onnx_path", None),
        "ort_cache_dir": getattr(wrapper, "ort_cache_dir", None),
        "ort_providers": getattr(wrapper, "ort_providers", None),
        "ort_trt_options": getattr(wrapper, "ort_trt_options", None),
    }
    _write_config(model_dir / "config.yaml", args, model_info, env, dry_run=args.dry_run)

    print(f"[benchmark] {wrapper.short_name}: warmup {args.warmup_iters}")
    warmup(wrapper.prepare_inputs, wrapper.run, samples, args.warmup_iters, device)
    print(f"[benchmark] {wrapper.short_name}: timing {args.bench_iters}")
    lat_df, lat_stats = run_latency_benchmark(
        wrapper.prepare_inputs,
        wrapper.run,
        samples,
        args.bench_iters,
        device,
        dry_run=args.dry_run,
    )
    _save_csv(lat_df, results_dir / "latencies.csv")

    prof = None
    sub_df = pd.DataFrame(columns=["model", "short_name", "submodule", "cuda_time_ms", "cpu_time_ms", "calls", "percent_of_labeled_cuda"])
    ops_df = pd.DataFrame(columns=["model", "short_name", "operation", "cuda_time_ms", "cpu_time_ms", "calls", "percent_of_backbone_ops_cuda"])
    kernels_df = pd.DataFrame(columns=["model", "short_name", "rank", "kernel_name", "self_cuda_time_ms", "cpu_time_ms", "calls", "cuda_mem_mb"])

    if not args.skip_profiler:
        print(f"[benchmark] {wrapper.short_name}: torch.profiler submodules")
        prof = run_profiler_pass(
            wrapper.prepare_inputs,
            wrapper.run,
            samples,
            model_dir,
            wrapper.short_name,
            device,
            wait_steps=args.profile_wait_steps,
            warmup_steps=args.profile_warmup_steps,
            active_steps=args.profile_active_steps,
        )
        sub_df = extract_labeled_times(prof, wrapper.submodule_labels).rename(columns={"label": "submodule"})
        sub_df.insert(0, "short_name", wrapper.short_name)
        sub_df.insert(0, "model", wrapper.name)
        kernels_df = extract_top_kernels(prof, top_k=5)
        kernels_df.insert(0, "short_name", wrapper.short_name)
        kernels_df.insert(0, "model", wrapper.name)

        print(f"[benchmark] {wrapper.short_name}: torch.profiler backbone ops")
        op_handles, _ = inject_backbone_op_hooks(wrapper.model, wrapper.spec.op_roots)
        try:
            bb_prof = run_profiler_pass(
                wrapper.prepare_inputs,
                wrapper.run,
                samples,
                model_dir,
                f"{wrapper.short_name}_backbone_ops",
                device,
                wait_steps=args.profile_wait_steps,
                warmup_steps=args.profile_warmup_steps,
                active_steps=args.profile_active_steps,
            )
            ops_df = extract_backbone_op_times(bb_prof)
            ops_df.insert(0, "short_name", wrapper.short_name)
            ops_df.insert(0, "model", wrapper.name)
        finally:
            for h in op_handles:
                h.remove()

    _save_csv(sub_df, results_dir / "submodules.csv")
    _save_csv(ops_df, results_dir / "backbone_ops.csv")
    _save_csv(kernels_df, results_dir / "kernels.csv")

    sys_df = estimate_system_breakdown(
        prof,
        kernels_df.drop(columns=["model", "short_name"], errors="ignore"),
        nsys_stats_path=model_dir / "nvidia_profiles" / "nsys_stats.txt",
        ncu_summary_path=model_dir / "nvidia_profiles" / "ncu_summary.txt",
    )
    sys_df.insert(0, "short_name", wrapper.short_name)
    sys_df.insert(0, "model", wrapper.name)
    _save_csv(sys_df, results_dir / "system_breakdown.csv")

    map_metrics: Dict[str, Any] = {"mAP_50_95": np.nan, "AP50": np.nan, "AP75": np.nan}
    if not args.skip_map and args.ann_file and not args.dry_run:
        print(f"[benchmark] {wrapper.short_name}: COCO mAP on fixed subset")
        map_json = results_dir / "coco_predictions.json"
        map_metrics = run_coco_map_evaluation(
            annotation_file=args.ann_file,
            samples=samples,
            prepare_fn=wrapper.prepare_inputs,
            run_fn=wrapper.run,
            output_to_coco_fn=wrapper.output_to_coco,
            output_json_path=str(map_json),
            max_images=min(args.map_max_images, len(samples)),
        )
    write_map_csv(map_metrics, str(results_dir / "map.csv"))

    summary_row: Dict[str, Any] = {
        "model": wrapper.name,
        "short_name": wrapper.short_name,
        "family": wrapper.spec.family,
        "paradigm": wrapper.spec.paradigm,
        "checkpoint": wrapper.checkpoint,
        "batch_size": args.batch_size,
        "subset_size": args.subset_size,
        "subset_seed": args.subset_seed,
        "warmup_iters": args.warmup_iters,
        "bench_iters": args.bench_iters,
        "precision": args.precision,
        "runtime": args.runtime,
        "backend": "ONNX Runtime + TensorRT EP" if args.runtime == "ort_trt" else "PyTorch/HuggingFace",
        "onnx_path": getattr(wrapper, "onnx_path", None),
        "ort_cache_dir": getattr(wrapper, "ort_cache_dir", None),
        "ort_providers": ";".join(getattr(wrapper, "ort_providers", []) or []),
        "postprocess_included": wrapper.spec.postprocess_included,
        "has_nms": wrapper.spec.has_nms,
        "torch_compile": bool(args.torch_compile),
        "compile_mode": args.compile_mode,
        # Compatibility aliases used by some team aggregation scripts.
        "mean_latency_ms": lat_stats["mean_cuda_latency_ms"],
        "std_latency_ms": lat_stats["std_cuda_latency_ms"],
        "throughput_fps": lat_stats["throughput_fps_cuda"],
        **lat_stats,
        **env,
        **map_metrics,
    }
    _save_csv(pd.DataFrame([summary_row]), results_dir / "summary.csv")

    if not args.skip_viz:
        generate_model_charts(str(model_dir), wrapper.short_name)
    wrapper.cleanup()
    return model_dir

def main() -> None:
    args = parse_args()
    _configure_runtime(args)
    if args.batch_size != 1:
        raise ValueError("Protocol violation: batch size must be 1.")
    device = _device_from_args(args)
    owner_dir = Path(args.output_dir) / args.owner
    owner_dir.mkdir(parents=True, exist_ok=True)
    samples = _prepare_samples(args, owner_dir)
    env = _environment_row(device)
    if not args.dry_run and "t4" not in str(env["gpu"]).lower():
        print(f"[benchmark] WARNING: protocol GPU should be NVIDIA Tesla T4, detected {env['gpu']}")
    model_names = resolve_model_list(args.models, allow_internal=args.dry_run)
    model_names = _map_model_names_for_runtime(model_names, args.runtime)
    print(f"[benchmark] runtime={args.runtime}")
    print(f"[benchmark] models={model_names}")
    print(f"[benchmark] output={owner_dir}")
    model_dirs: List[Path] = []
    failures: List[Dict[str, str]] = []
    for name in model_names:
        try:
            model_dirs.append(run_one_model(name, args, owner_dir, samples, device, env))
        except Exception as exc:
            failures.append({"model": name, "error": repr(exc)})
            print(f"[benchmark] ERROR for {name}: {exc}")
            if args.dry_run:
                raise
    if failures:
        _save_csv(pd.DataFrame(failures), owner_dir / "results" / "failures.csv")
    _aggregate(owner_dir, model_dirs)
    if not args.skip_viz:
        generate_aggregate_charts(str(owner_dir))
    if not args.no_zip:
        zip_path = Path(args.output_dir) / args.zip_name
        _zip_dir(owner_dir, zip_path)
        print(f"[benchmark] ZIP saved: {zip_path}")
    if failures:
        raise RuntimeError(f"Some models failed: {failures}")


if __name__ == "__main__":
    main()
