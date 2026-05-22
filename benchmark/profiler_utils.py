"""
profiler_utils.py — Profiler Configuration, CUDA Event Timing, and Kernel Analysis
====================================================================================

This module provides three distinct measurement mechanisms:

1. **CUDA Event Timing** (``run_cuda_event_benchmark``):
   The primary latency measurement tool. Uses ``torch.cuda.Event`` to record
   GPU-side timestamps, giving true wall-clock inference duration. This is
   used for the 1000-iteration micro-benchmark.

2. **torch.profiler Integration** (``create_profiler_context``):
   A secondary, deeper analysis tool. The native PyTorch profiler captures
   per-operator traces, CUDA kernel details, memory allocation, and
   call stacks. Exports to Chrome Tracing JSON and TensorBoard.

3. **Kernel Analysis** (``extract_top_kernels``, ``extract_submodule_times``):
   Post-processing utilities that parse profiler output to extract the
   most expensive CUDA kernels and per-sub-module time breakdowns.

Why separate CUDA Events from torch.profiler?
    torch.profiler introduces ~5-15% overhead due to trace collection,
    memory tracking, and Python callback execution. CUDA Events have
    negligible overhead (<0.1%). We use Events for accurate timing and
    the profiler for qualitative trace analysis.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.profiler import (
    ProfilerActivity,
    profile,
    record_function,
    schedule,
    tensorboard_trace_handler,
)

# ============================================================================
# Warmup
# ============================================================================


def warmup(
    model: nn.Module,
    image: List[torch.Tensor],
    n_iters: int = 50,
) -> None:
    """Run warmup inference passes to stabilize GPU performance.

    Warmup is essential for accurate benchmarking because:

    1. **CUDA Context Initialization**: The first CUDA operation on a device
       triggers lazy context creation (~200-500ms overhead).
    2. **JIT Compilation**: PyTorch and CUDA may JIT-compile certain kernels
       on first invocation (e.g., cuDNN autotuning).
    3. **Memory Allocator Warmup**: PyTorch's caching allocator needs to
       build up its memory pool. Early allocations trigger ``cudaMalloc``
       system calls; later ones are served from the cache.
    4. **GPU Clock Stabilization**: The T4 GPU dynamically adjusts its
       clock frequency based on load. Warmup brings it to steady state.

    Parameters
    ----------
    model : nn.Module
        Detection model in eval mode on GPU.
    image : List[torch.Tensor]
        Input image(s) already on GPU. Format: ``List[Tensor[C, H, W]]``.
    n_iters : int
        Number of warmup iterations. Default is 50, which is sufficient
        for T4 GPU stabilization.

    Notes
    -----
    ``torch.cuda.synchronize()`` is called after each iteration to ensure
    the GPU actually completes the work (not just queues it). Without
    synchronization, warmup iterations would be pipelined and the GPU
    might not reach steady state by the end.
    """
    print(f"[profiler] Running {n_iters} warmup iterations...")
    with torch.no_grad():
        for i in range(n_iters):
            _ = model(image)
            # Synchronize to ensure each warmup pass actually completes
            # on the GPU before starting the next one.
            torch.cuda.synchronize()
    print("[profiler] Warmup complete.")


# ============================================================================
# CUDA Event Micro-Benchmark
# ============================================================================


def run_cuda_event_benchmark(
    model: nn.Module,
    image: List[torch.Tensor],
    n_iters: int = 1000,
) -> Tuple[np.ndarray, float, float, float]:
    """Run the closed-loop micro-benchmark using CUDA Events.

    This is the primary latency measurement method. For each of the
    ``n_iters`` iterations:

    1. Record a CUDA start event (GPU timestamp).
    2. Execute the model forward pass.
    3. Record a CUDA end event (GPU timestamp).
    4. Synchronize the GPU (wait for completion).
    5. Compute elapsed time using ``start.elapsed_time(end)``.

    Why CUDA Events and not ``time.time()``?
        CUDA operations are **asynchronous**: the CPU enqueues work onto the
        GPU command queue and immediately returns. ``time.time()`` would
        measure only the CPU-side **submission** time, not the actual GPU
        **execution** time. CUDA Events record timestamps directly on the
        GPU clock, measuring true wall-clock duration of GPU work.

    Why ``synchronize()`` after each iteration?
        Without synchronization, the CPU would race ahead, recording events
        for future iterations before the GPU finishes current ones. This
        would cause event timestamps to overlap, producing incorrect
        elapsed times.

    Parameters
    ----------
    model : nn.Module
        Detection model in eval mode on GPU.
    image : List[torch.Tensor]
        Input image(s) already on GPU.
    n_iters : int
        Number of timed iterations. Default is 1000.

    Returns
    -------
    latencies : np.ndarray
        Array of shape ``(n_iters,)`` containing per-iteration latency
        in milliseconds.
    mean_ms : float
        Mean latency across all iterations (ms).
    std_ms : float
        Standard deviation of latency (ms).
    p95_ms : float
        95th percentile of latency (ms).

    Raises
    ------
    RuntimeError
        If CUDA is not available.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for CUDA Event timing. "
            "Please enable GPU runtime in Colab."
        )

    latencies = np.zeros(n_iters, dtype=np.float64)

    # Pre-create event objects outside the loop to avoid allocation overhead.
    # enable_timing=True is required to record GPU timestamps.
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    print(f"[profiler] Running {n_iters} timed iterations...")
    with torch.no_grad():
        for i in range(n_iters):
            # Record start timestamp on the GPU
            start_event.record()

            # --- Model Forward Pass ---
            _ = model(image)

            # Record end timestamp on the GPU
            end_event.record()

            # CRITICAL: Wait for the GPU to finish ALL work up to end_event.
            # Without this, elapsed_time() would return garbage because the
            # end event hasn't been processed yet.
            torch.cuda.synchronize()

            # elapsed_time returns milliseconds (float)
            latencies[i] = start_event.elapsed_time(end_event)

    mean_ms = float(np.mean(latencies))
    std_ms = float(np.std(latencies))
    p95_ms = float(np.percentile(latencies, 95))

    print(f"[profiler] Benchmark complete: {mean_ms:.3f} ± {std_ms:.3f} ms (p95: {p95_ms:.3f} ms)")
    return latencies, mean_ms, std_ms, p95_ms


# ============================================================================
# torch.profiler Integration
# ============================================================================


def create_profiler_context(
    output_dir: str,
    model_name: str,
    wait_steps: int = 1,
    warmup_steps: int = 5,
    active_steps: int = 10,
    repeat: int = 1,
) -> profile:
    """Create a configured ``torch.profiler.profile`` context manager.

    The profiler is configured to:
    - Record both CPU and CUDA activities.
    - Capture tensor shapes and memory allocation/deallocation events.
    - Record Python call stacks for source attribution.
    - Export Chrome Tracing JSON files (for Perfetto / chrome://tracing).
    - Export TensorBoard logs (for ``tensorboard --logdir``).

    The profiling schedule uses a ``wait → warmup → active`` pattern:
    - **Wait** (1 step): No profiling, letting the system stabilize.
    - **Warmup** (5 steps): Profiler is active but results are discarded
      (avoids capturing profiler startup overhead).
    - **Active** (10 steps): Results are captured and exported.

    Total steps required: ``wait + warmup + active = 16``.

    Parameters
    ----------
    output_dir : str
        Base directory for profiler output files.
    model_name : str
        Model identifier used in filenames (e.g., ``"faster_rcnn_r50"``).
    wait_steps : int
        Number of wait steps in the schedule.
    warmup_steps : int
        Number of warmup steps (profiled but discarded).
    active_steps : int
        Number of actively profiled steps.
    repeat : int
        Number of times to repeat the schedule cycle.

    Returns
    -------
    torch.profiler.profile
        A configured profiler context manager. Use with ``with`` statement.

    Examples
    --------
    >>> prof = create_profiler_context("./outputs", "faster_rcnn_r50")
    >>> total_steps = 1 + 5 + 10  # wait + warmup + active
    >>> with prof:
    ...     for step in range(total_steps):
    ...         model(image)
    ...         prof.step()
    """
    # Create output directories
    trace_dir = os.path.join(output_dir, "traces")
    tb_dir = os.path.join(output_dir, "tensorboard", model_name)
    os.makedirs(trace_dir, exist_ok=True)
    os.makedirs(tb_dir, exist_ok=True)

    # Chrome trace export path
    trace_path = os.path.join(trace_dir, f"{model_name}_trace.json")

    def _trace_handler(prof_instance: Any) -> None:
        """Custom trace handler: exports both Chrome JSON and TensorBoard."""
        # 1. Chrome Tracing JSON — for Perfetto UI or chrome://tracing
        # We do this first to have our predictable filename for the results package.
        try:
            prof_instance.export_chrome_trace(trace_path)
            print(f"[profiler] Chrome trace exported: {trace_path}")
        except RuntimeError as e:
            # Some PyTorch versions (or Kineto) allow only one export.
            print(f"[profiler] Note: Manual chrome trace export skipped/failed: {e}")

        # 2. TensorBoard — for interactive exploration
        # tb_handler also calls export_chrome_trace internally.
        try:
            tb_handler = tensorboard_trace_handler(tb_dir)
            tb_handler(prof_instance)
            print(f"[profiler] TensorBoard logs exported: {tb_dir}")
        except RuntimeError as e:
            print(f"[profiler] Note: TensorBoard export skipped/failed: {e}")
        except Exception as e:
            print(f"[profiler] Warning: Unexpected error during TensorBoard export: {e}")

    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(
            wait=wait_steps,
            warmup=warmup_steps,
            active=active_steps,
            repeat=repeat,
        ),
        on_trace_ready=_trace_handler,
        record_shapes=True,      # Record input tensor shapes
        profile_memory=True,     # Track memory allocations
        with_stack=True,         # Record Python call stacks
    )

    return prof


# ============================================================================
# Kernel and Sub-Module Analysis
# ============================================================================


def extract_top_kernels(
    prof: profile,
    top_k: int = 5,
) -> pd.DataFrame:
    """Extract the top-K most expensive CUDA kernels from profiler output.

    Parses the profiler's key averages to identify the CUDA kernels that
    consume the most GPU time. This helps identify computational bottlenecks
    (e.g., large GEMM operations in RoI Heads, NMS sorting).

    Parameters
    ----------
    prof : torch.profiler.profile
        A completed profiler context (after ``__exit__``).
    top_k : int
        Number of top kernels to return.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - ``kernel_name``: CUDA kernel or operator name.
        - ``self_cuda_time_ms``: Total self CUDA time (ms).
        - ``cpu_time_ms``: Total CPU time (ms).
        - ``calls``: Number of invocations.
        - ``cuda_mem_mb``: CUDA memory allocated (MB).
    """
    events = prof.key_averages()

    rows = []
    for evt in events:
        # Safely get self CUDA time (handle potential missing attribute in some torch versions)
        self_cuda_ms = 0.0
        if hasattr(evt, "self_cuda_time_total"):
            self_cuda_ms = evt.self_cuda_time_total / 1000.0
        elif hasattr(evt, "self_device_time_total"): # Backend-agnostic name in newer torch
            self_cuda_ms = evt.self_device_time_total / 1000.0

        if self_cuda_ms > 0:
            rows.append({
                "kernel_name": evt.key,
                "self_cuda_time_ms": self_cuda_ms,
                "cpu_time_ms": evt.cpu_time_total / 1000.0 if hasattr(evt, "cpu_time_total") else 0.0,
                "calls": evt.count,
                "cuda_mem_mb": (
                    evt.cuda_memory_usage / (1024 * 1024)
                    if hasattr(evt, "cuda_memory_usage")
                    else 0.0
                ),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        print("[profiler] WARNING: No CUDA events found in profiler output.")
        return df

    # Sort by self CUDA time descending, take top-K
    df = df.sort_values("self_cuda_time_ms", ascending=False).head(top_k)
    df = df.reset_index(drop=True)
    return df


def extract_submodule_times(
    prof: profile,
    labels: List[str],
) -> Dict[str, float]:
    """Extract per-sub-module CUDA times from ``record_function`` labels.

    Scans the profiler events for entries matching the ``record_function``
    labels injected by our hooks (e.g., ``"Backbone"``, ``"FPN"``,
    ``"RPN"``, ``"RoI-Heads"``). Returns the total CUDA time for each.

    Parameters
    ----------
    prof : torch.profiler.profile
        A completed profiler context.
    labels : List[str]
        The ``record_function`` labels to search for. Must match exactly
        the labels used in ``inject_submodule_hooks()``.

    Returns
    -------
    Dict[str, float]
        Mapping from label to total CUDA time in milliseconds.
        Labels not found in the trace will have a value of 0.0.
    """
    events = prof.key_averages()
    times: Dict[str, float] = {label: 0.0 for label in labels}

    for evt in events:
        if evt.key in times:
            # Safely get self CUDA time (microseconds -> milliseconds)
            if hasattr(evt, "self_cuda_time_total"):
                times[evt.key] = evt.self_cuda_time_total / 1000.0
            elif hasattr(evt, "self_device_time_total"):
                times[evt.key] = evt.self_device_time_total / 1000.0
            else:
                # If no CUDA/Device time attribute is found, fallback to 0.0
                times[evt.key] = 0.0

    return times


def extract_backbone_op_times(
    prof: profile,
) -> Dict[str, float]:
    """Extract fine-grained backbone operation times.

    Parses profiler events for the backbone operation labels
    (``"Backbone::Conv2d"``, ``"Backbone::BatchNorm2d"``,
    ``"Backbone::ReLU"``).

    Parameters
    ----------
    prof : torch.profiler.profile
        A completed profiler context.

    Returns
    -------
    Dict[str, float]
        Mapping from operation label to total CUDA time (ms).
    """
    op_labels = ["Backbone::Conv2d", "Backbone::BatchNorm2d", "Backbone::ReLU"]
    events = prof.key_averages()
    times: Dict[str, float] = {label: 0.0 for label in op_labels}

    for evt in events:
        if evt.key in times:
            # Safely get self CUDA time
            if hasattr(evt, "self_cuda_time_total"):
                times[evt.key] = evt.self_cuda_time_total / 1000.0
            elif hasattr(evt, "self_device_time_total"):
                times[evt.key] = evt.self_device_time_total / 1000.0
            else:
                times[evt.key] = 0.0

    return times


# ============================================================================
# Terminal Output Formatting
# ============================================================================


def print_benchmark_summary(
    model_name: str,
    mean_ms: float,
    std_ms: float,
    p95_ms: float,
    n_iters: int,
    params_m: float,
    submodule_times: Optional[Dict[str, float]] = None,
    top_kernels: Optional[pd.DataFrame] = None,
    backbone_op_times: Optional[Dict[str, float]] = None,
) -> None:
    """Print a formatted summary of benchmark results to the terminal.

    Parameters
    ----------
    model_name : str
        Human-readable model name.
    mean_ms : float
        Mean inference latency (ms).
    std_ms : float
        Standard deviation of inference latency (ms).
    n_iters : int
        Number of timed iterations.
    submodule_times : Dict[str, float], optional
        Per-sub-module CUDA times from profiler.
    top_kernels : pd.DataFrame, optional
        Top-K most expensive CUDA kernels.
    backbone_op_times : Dict[str, float], optional
        Backbone operation breakdown times.
    """
    separator = "=" * 70
    print(f"\n{separator}")
    print(f"  BENCHMARK RESULTS: {model_name}")
    print(separator)
    print(f"  Params (M):    {params_m:.1f} M")
    print(f"  Iterations:    {n_iters}")
    print(f"  Mean Latency:  {mean_ms:.3f} ms")
    print(f"  Std Deviation: {std_ms:.3f} ms")
    print(f"  p95 Latency:   {p95_ms:.3f} ms")
    print(f"  Throughput:    {1000.0 / mean_ms:.1f} FPS")
    print(separator)

    if submodule_times:
        print("\n  Sub-Module Breakdown (from torch.profiler):")
        print(f"  {'Sub-Module':<25} {'CUDA Time (ms)':>15} {'% of Total':>12}")
        print(f"  {'-'*25} {'-'*15} {'-'*12}")

        total = sum(submodule_times.values())
        for label, time_ms in submodule_times.items():
            pct = (time_ms / total * 100) if total > 0 else 0.0
            print(f"  {label:<25} {time_ms:>15.3f} {pct:>11.1f}%")
        print(f"  {'TOTAL':<25} {total:>15.3f} {'100.0%':>12}")

    if backbone_op_times:
        print("\n  Backbone Operation Breakdown:")
        print(f"  {'Operation':<30} {'CUDA Time (ms)':>15}")
        print(f"  {'-'*30} {'-'*15}")
        for label, time_ms in backbone_op_times.items():
            # Strip the "Backbone::" prefix for display
            display_name = label.replace("Backbone::", "")
            print(f"  {display_name:<30} {time_ms:>15.3f}")

    if top_kernels is not None and not top_kernels.empty:
        print(f"\n  Top {len(top_kernels)} Most Expensive CUDA Kernels:")
        print(f"  {'#':<4} {'Kernel':<45} {'CUDA (ms)':>10} {'Calls':>7}")
        print(f"  {'-'*4} {'-'*45} {'-'*10} {'-'*7}")
        for idx, row in top_kernels.iterrows():
            name = row["kernel_name"][:44]
            print(
                f"  {idx+1:<4} {name:<45} "
                f"{row['self_cuda_time_ms']:>10.3f} "
                f"{row['calls']:>7}"
            )

    print(f"\n{separator}\n")
