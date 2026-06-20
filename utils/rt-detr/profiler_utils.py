"""Timing, profiling and CSV extraction helpers."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.profiler import ProfilerActivity, profile, schedule, tensorboard_trace_handler


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def warmup(
    prepare_fn: Callable[[Any], Any],
    run_fn: Callable[[Any], Any],
    samples: Sequence[Any],
    n_iters: int,
    device: torch.device,
) -> None:
    with torch.no_grad():
        for i in range(n_iters):
            prepared = prepare_fn(samples[i % len(samples)])
            _ = run_fn(prepared)
            _sync_if_cuda(device)


def run_latency_benchmark(
    prepare_fn: Callable[[Any], Any],
    run_fn: Callable[[Any], Any],
    samples: Sequence[Any],
    n_iters: int,
    device: torch.device,
    dry_run: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run batch-size-1 timing.

    CUDA Event latency is mandatory for real runs.  CPU wall timing is always
    recorded as a companion metric, mainly for Python/post-processing overhead.
    In dry_run mode on CPU, cuda_latency_ms is filled with the CPU wall value
    and marked by the caller in config.yaml.
    """
    if device.type != "cuda" and not dry_run:
        raise RuntimeError("CUDA is required for protocol timing. Use --dry-run only for smoke tests.")
    rows: List[Dict[str, Any]] = []
    use_cuda_events = device.type == "cuda" and torch.cuda.is_available()
    start_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
    end_event = torch.cuda.Event(enable_timing=True) if use_cuda_events else None

    with torch.no_grad():
        for i in range(n_iters):
            sample = samples[i % len(samples)]
            t0 = time.perf_counter()
            prepared = prepare_fn(sample)
            if use_cuda_events:
                assert start_event is not None and end_event is not None
                start_event.record()
                _ = run_fn(prepared)
                end_event.record()
                torch.cuda.synchronize(device)
                cuda_ms = float(start_event.elapsed_time(end_event))
            else:
                _ = run_fn(prepared)
                cuda_ms = None
            _sync_if_cuda(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            if cuda_ms is None:
                cuda_ms = wall_ms
            rows.append(
                {
                    "iteration": i,
                    "image_id": int(getattr(sample, "image_id", -1)),
                    "file_name": str(getattr(sample, "file_name", "")),
                    "cuda_latency_ms": cuda_ms,
                    "wall_latency_ms": wall_ms,
                }
            )
    df = pd.DataFrame(rows)
    lat = df["cuda_latency_ms"].astype(float).to_numpy()
    wall = df["wall_latency_ms"].astype(float).to_numpy()
    stats = {
        "mean_cuda_latency_ms": float(np.mean(lat)),
        "std_cuda_latency_ms": float(np.std(lat)),
        "p50_cuda_latency_ms": float(np.percentile(lat, 50)),
        "p90_cuda_latency_ms": float(np.percentile(lat, 90)),
        "p99_cuda_latency_ms": float(np.percentile(lat, 99)),
        "mean_wall_latency_ms": float(np.mean(wall)),
        "std_wall_latency_ms": float(np.std(wall)),
        "throughput_fps_cuda": float(1000.0 / max(np.mean(lat), 1e-9)),
    }
    return df, stats


def create_profiler_context(
    output_dir: os.PathLike[str] | str,
    model_name: str,
    device: torch.device,
    wait_steps: int = 1,
    warmup_steps: int = 5,
    active_steps: int = 10,
    repeat: int = 1,
) -> profile:
    trace_dir = Path(output_dir) / "traces"
    tb_dir = Path(output_dir) / "tensorboard" / model_name
    trace_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"{model_name}_trace.json"
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda" and torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    def handler(prof_instance: Any) -> None:
        try:
            prof_instance.export_chrome_trace(str(trace_path))
        except Exception as exc:
            print(f"[profiler] chrome trace export warning: {exc}")
        try:
            tensorboard_trace_handler(str(tb_dir))(prof_instance)
        except Exception as exc:
            print(f"[profiler] tensorboard export warning: {exc}")

    return profile(
        activities=activities,
        schedule=schedule(wait=wait_steps, warmup=warmup_steps, active=active_steps, repeat=repeat),
        on_trace_ready=handler,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    )


def run_profiler_pass(
    prepare_fn: Callable[[Any], Any],
    run_fn: Callable[[Any], Any],
    samples: Sequence[Any],
    output_dir: os.PathLike[str] | str,
    model_name: str,
    device: torch.device,
    wait_steps: int = 1,
    warmup_steps: int = 5,
    active_steps: int = 10,
) -> profile:
    total = wait_steps + warmup_steps + active_steps
    prof = create_profiler_context(
        output_dir=output_dir,
        model_name=model_name,
        device=device,
        wait_steps=wait_steps,
        warmup_steps=warmup_steps,
        active_steps=active_steps,
    )
    with torch.no_grad(), prof:
        for i in range(total):
            prepared = prepare_fn(samples[i % len(samples)])
            _ = run_fn(prepared)
            _sync_if_cuda(device)
            prof.step()
    return prof


def _device_time_ms(evt: Any) -> float:
    if hasattr(evt, "self_cuda_time_total"):
        return float(evt.self_cuda_time_total) / 1000.0
    if hasattr(evt, "self_device_time_total"):
        return float(evt.self_device_time_total) / 1000.0
    return 0.0


def _cpu_time_ms(evt: Any) -> float:
    if hasattr(evt, "cpu_time_total"):
        return float(evt.cpu_time_total) / 1000.0
    return 0.0


def extract_labeled_times(prof: profile, labels: Sequence[str]) -> pd.DataFrame:
    label_set = set(labels)
    rows: List[Dict[str, Any]] = []
    for evt in prof.key_averages():
        if evt.key in label_set:
            rows.append(
                {
                    "label": evt.key,
                    "cuda_time_ms": _device_time_ms(evt),
                    "cpu_time_ms": _cpu_time_ms(evt),
                    "calls": int(getattr(evt, "count", 0)),
                }
            )
    seen = {r["label"] for r in rows}
    for label in labels:
        if label not in seen:
            rows.append({"label": label, "cuda_time_ms": 0.0, "cpu_time_ms": 0.0, "calls": 0})
    df = pd.DataFrame(rows)
    total = float(df["cuda_time_ms"].sum()) if not df.empty else 0.0
    df["percent_of_labeled_cuda"] = df["cuda_time_ms"].apply(lambda x: (x / total * 100.0) if total > 0 else 0.0)
    return df.sort_values(["cuda_time_ms", "cpu_time_ms"], ascending=False).reset_index(drop=True)


def extract_backbone_op_times(prof: profile) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for evt in prof.key_averages():
        if str(evt.key).startswith("Backbone::"):
            rows.append(
                {
                    "operation": str(evt.key).replace("Backbone::", ""),
                    "cuda_time_ms": _device_time_ms(evt),
                    "cpu_time_ms": _cpu_time_ms(evt),
                    "calls": int(getattr(evt, "count", 0)),
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=["operation", "cuda_time_ms", "cpu_time_ms", "calls"])
    total = float(df["cuda_time_ms"].sum()) if not df.empty else 0.0
    df["percent_of_backbone_ops_cuda"] = df["cuda_time_ms"].apply(lambda x: (x / total * 100.0) if total > 0 else 0.0)
    return df.sort_values(["cuda_time_ms", "cpu_time_ms"], ascending=False).reset_index(drop=True)


def _is_kernel_like(key: str) -> bool:
    low = key.lower()
    if key.startswith("ProfilerStep") or key.startswith("Backbone") or key in {"Forward", "PostProcess", "PreProcess"}:
        return False
    return (
        key.startswith("aten::")
        or "cudnn" in low
        or "gemm" in low
        or "conv" in low
        or "attention" in low
        or "softmax" in low
        or "memcpy" in low
        or "cuda" in low
    )


def extract_top_kernels(prof: profile, top_k: int = 5) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for evt in prof.key_averages():
        cuda_ms = _device_time_ms(evt)
        key = str(evt.key)
        if cuda_ms <= 0 and not key.startswith("aten::"):
            continue
        if not _is_kernel_like(key):
            continue
        rows.append(
            {
                "kernel_name": key,
                "self_cuda_time_ms": cuda_ms,
                "cpu_time_ms": _cpu_time_ms(evt),
                "calls": int(getattr(evt, "count", 0)),
                "cuda_mem_mb": float(getattr(evt, "cuda_memory_usage", 0.0)) / (1024.0 * 1024.0),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["rank", "kernel_name", "self_cuda_time_ms", "cpu_time_ms", "calls", "cuda_mem_mb"])
    df = df.sort_values(["self_cuda_time_ms", "cpu_time_ms"], ascending=False).head(top_k).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def _sum_events_matching(prof: profile, patterns: Sequence[str]) -> float:
    total = 0.0
    for evt in prof.key_averages():
        key = str(evt.key).lower()
        if any(p in key for p in patterns):
            total += _device_time_ms(evt)
    return total


def _parse_nsys_stats(path: Path) -> Dict[str, float]:
    """Best-effort parser for text exported by nsys stats.

    Nsight output formats vary by version.  This function intentionally errs on
    the side of returning an empty dict rather than a misleading number.
    """
    out: Dict[str, float] = {}
    if not path.exists():
        return out
    text = path.read_text(errors="ignore")
    # Common rows include cudaLaunchKernel and cudaMemcpy with a total time column.
    for name, pattern in [("kernel_launch_overhead_ms", r"cudaLaunchKernel[^\n]*"), ("memory_transfer_ms", r"cudaMemcpy[^\n]*")]:
        vals: List[float] = []
        for line in re.findall(pattern, text, flags=re.IGNORECASE):
            nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", line)]
            if nums:
                vals.append(nums[0])
        if vals:
            # Nsight often reports nanoseconds or microseconds depending on table;
            # store as raw-derived estimate and document the source in the CSV.
            out[name] = sum(vals)
    return out


def estimate_system_breakdown(
    prof: Optional[profile],
    kernels_df: pd.DataFrame,
    nsys_stats_path: Optional[os.PathLike[str] | str] = None,
    ncu_summary_path: Optional[os.PathLike[str] | str] = None,
) -> pd.DataFrame:
    gpu_compute_ms = float(kernels_df["self_cuda_time_ms"].sum()) if not kernels_df.empty else 0.0
    memory_transfer_ms = 0.0
    kernel_launch_ms = 0.0
    cpu_python_ms = 0.0
    source_notes: Dict[str, str] = {
        "gpu_compute": "torch.profiler kernels.csv; improve with Nsight Compute ncu_summary.txt",
        "memory_transfer": "torch.profiler copy/memcpy events; improve with Nsight Systems nsys_stats.txt",
        "kernel_launch_overhead": "requires Nsight Systems for precise value",
        "cpu_python": "torch.profiler CPU total minus labeled CUDA approximation; improve with py-spy",
    }
    if prof is not None:
        memory_transfer_ms = _sum_events_matching(prof, ["memcpy", "copy_"])
        total_cpu = sum(_cpu_time_ms(evt) for evt in prof.key_averages())
        total_device = sum(_device_time_ms(evt) for evt in prof.key_averages())
        cpu_python_ms = max(0.0, total_cpu - total_device)
    if nsys_stats_path is not None:
        parsed = _parse_nsys_stats(Path(nsys_stats_path))
        if "memory_transfer_ms" in parsed:
            memory_transfer_ms = parsed["memory_transfer_ms"]
            source_notes["memory_transfer"] = f"parsed from {nsys_stats_path}"
        if "kernel_launch_overhead_ms" in parsed:
            kernel_launch_ms = parsed["kernel_launch_overhead_ms"]
            source_notes["kernel_launch_overhead"] = f"parsed from {nsys_stats_path}"
    components = [
        ("gpu_compute", gpu_compute_ms),
        ("memory_transfer", memory_transfer_ms),
        ("kernel_launch_overhead", kernel_launch_ms),
        ("cpu_python", cpu_python_ms),
    ]
    total = sum(max(0.0, x[1]) for x in components)
    rows = []
    for name, value in components:
        rows.append(
            {
                "component": name,
                "time_ms": float(value),
                "percent_of_estimated_total": (float(value) / total * 100.0) if total > 0 else 0.0,
                "source": source_notes[name],
            }
        )
    return pd.DataFrame(rows)
