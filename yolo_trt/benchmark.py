"""benchmark_engine() — locked protocol (warmup 50 / 1000 timed, CUDA events,
batch=1) + GPU utilization, memory footprint and engine-load-time capture.

Timing uses CUDA events bracketing the SAME work in every variant
(H2D + engine + D2H) so numbers are comparable to the FP32 study. A second
pass times graph replay (or raw enqueue) without per-iteration host sync to
expose the pure dispatch saving.
"""
from __future__ import annotations

import numpy as np

from . import config as C
from .preprocess import letterbox_into
from .trt_runtime import TRTRunner, _ck


def _stats(lat_ms):
    a = np.asarray(lat_ms, dtype=np.float64)
    return dict(p50_ms=float(np.median(a)), mean_ms=float(np.mean(a)),
                p99_ms=float(np.percentile(a, 99)), std_ms=float(np.std(a)),
                fps=float(1000.0 / np.median(a)), n=int(a.size))


def _gpu_telemetry():
    """(util %, mem MB) via NVML — best-effort."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        u = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        m = pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e6
        return float(u), float(m)
    except Exception:
        return float("nan"), float("nan")


def benchmark_engine(engine_path, image_path=None,
                     use_cuda_graph: bool = True,
                     warmup: int = C.WARMUP_ITERS,
                     timed: int = C.TIMED_ITERS) -> dict:
    from cuda import cudart

    runner = TRTRunner(engine_path, use_cuda_graph=use_cuda_graph)
    try:
        # preprocess once, straight into the pinned input buffer
        try:
            letterbox_into(runner.input_host,
                           image_path or C.LATENCY_IMAGE, C.IMG_SIZE)
        except Exception:
            rng = np.random.default_rng(C.SEED)
            runner.input_host[...] = rng.random(
                runner.input_host.shape, dtype=np.float32)

        for _ in range(warmup):
            runner.run_inference_async()
        runner.synchronize()

        s = _ck(cudart.cudaEventCreate())
        e = _ck(cudart.cudaEventCreate())
        lat = []
        for _ in range(timed):
            runner.synchronize()
            _ck(cudart.cudaEventRecord(s, runner.stream))
            runner.run_inference_async()
            _ck(cudart.cudaEventRecord(e, runner.stream))
            runner.synchronize()
            lat.append(_ck(cudart.cudaEventElapsedTime(s, e)))
        stats = _stats(lat)

        # dispatch-free steady state: enqueue back-to-back, sync once / 100
        import time as _t
        runner.synchronize()
        t0 = _t.perf_counter()
        for _ in range(timed):
            runner.run_inference_async()
        runner.synchronize()
        stats["pipelined_ms_per_img"] = (
            (_t.perf_counter() - t0) * 1000.0 / timed)

        util, mem = _gpu_telemetry()
        stats.update(gpu_util_pct=util, gpu_mem_mb=mem,
                     engine_load_s=round(runner.load_time_s, 3),
                     cuda_graph=use_cuda_graph,
                     warmup=warmup, timed=timed, batch=C.BATCH)
        _ck(cudart.cudaEventDestroy(s)); _ck(cudart.cudaEventDestroy(e))
        return stats
    finally:
        runner.close()
