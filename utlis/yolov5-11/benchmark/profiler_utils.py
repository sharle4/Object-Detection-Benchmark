"""
Latency profiling utilities.

Uses CUDA events (not Python `time.perf_counter`) because Python timers
include kernel launch overhead and host-device sync noise. CUDA events
record GPU-side timestamps, giving sub-millisecond accuracy for the
sub-10 ms p50 latencies we routinely see on Tesla T4.

Statistics: p50 / p95 / p99 / mean / std / min / max + throughput.
"""
from __future__ import annotations

import gc
from typing import Callable

import numpy as np
import torch


def cuda_sync() -> None:
    """Force GPU to finish all pending work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def free_memory() -> None:
    """Drop Python refs + flush CUDA caching allocator + reset peak counter."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def benchmark_inference(
    forward_fn: Callable,
    input_tensor: torch.Tensor | None,
    warmup: int = 50,
    iters: int = 1000,
    label: str = "",
) -> dict:
    """
    Rigorous latency benchmark using CUDA events.

    Args:
        forward_fn:   callable taking input_tensor and returning predictions
        input_tensor: pre-allocated tensor on GPU (no H2D inside the loop).
                      Pass None when forward_fn ignores its argument (e.g.
                      Ultralytics end-to-end predictors that build inputs
                      internally).
        warmup:       non-measured iterations to stabilize caches / autotune
        iters:        measured iterations
        label:        printed identifier

    Returns:
        dict with p50, p95, p99, mean, std, min, max in ms, plus throughput
        (img/s at batch=1) and the raw per-iteration timings.
    """
    # Warmup — drop the first batch of timings entirely. autotune, kernel
    # selection, and JIT compilation all hit here.
    for _ in range(warmup):
        _ = forward_fn(input_tensor)
    cuda_sync()

    # Measurement
    times_ms = np.zeros(iters, dtype=np.float64)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    for i in range(iters):
        start_event.record()
        _ = forward_fn(input_tensor)
        end_event.record()
        cuda_sync()
        times_ms[i] = start_event.elapsed_time(end_event)

    stats = {
        "p50":        float(np.percentile(times_ms, 50)),
        "p95":        float(np.percentile(times_ms, 95)),
        "p99":        float(np.percentile(times_ms, 99)),
        "mean":       float(np.mean(times_ms)),
        "std":        float(np.std(times_ms)),
        "min":        float(np.min(times_ms)),
        "max":        float(np.max(times_ms)),
        "throughput": float(1000.0 / np.median(times_ms)),  # imgs/s at batch=1
        "raw":        times_ms.tolist(),
    }
    print(
        f"[BENCH] {label:35s}  "
        f"p50={stats['p50']:.3f} ms  "
        f"p99={stats['p99']:.3f} ms  "
        f"std={stats['std']:.3f}  "
        f"throughput={stats['throughput']:.1f} img/s"
    )
    return stats


def peak_memory_MB() -> float:
    """Peak GPU memory since last reset, in megabytes."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated() / 1024 ** 2
