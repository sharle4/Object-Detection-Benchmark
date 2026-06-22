"""TRTRunner — host-overhead-free execution of a serialized engine.

This file is where the report's central finding (60-82 % host-bound FP32
baselines, 0.4-0.6 s p99 tails) gets fixed:

  * persistent IExecutionContext      — created once, reused for the process
                                        lifetime (context creation is ms-
                                        scale and allocates activations)
  * preallocated device buffers       — set_tensor_address() once; no per-
                                        call allocation or binding lookups
  * pinned (page-locked) host memory  — cudaMemcpyAsync can DMA directly;
                                        pageable memory forces a hidden
                                        staging copy AND a synchronizing path
  * async H2D / D2H on one stream     — copy-in, execute, copy-out are all
                                        enqueued without touching the host
  * exactly ONE sync per inference    — a single cudaStreamSynchronize at
                                        the end; no per-op device<->host
                                        round-trips (this is what collapses
                                        the p99 tail)
  * enqueueV3                         — the TRT-10 zero-overhead launch API
  * CUDA Graph capture & replay       — the entire H2D + engine + D2H
                                        sequence becomes ONE graph launch:
                                        per-inference CPU cost drops from
                                        hundreds of kernel-launch syscalls
                                        to a single cudaGraphLaunch. This is
                                        the terminal form of "reduced host
                                        dispatch" from the FP32 study.
  * MultiStreamRunner                 — N contexts on N streams sharing one
                                        engine (weights shared, activations
                                        per-context) for concurrent feeds.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import config as C


def _ck(ret):
    """cuda-python returns (err, *vals) tuples — check and unwrap."""
    err, *vals = ret if isinstance(ret, tuple) else (ret,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {err}")
    return vals[0] if len(vals) == 1 else (vals if vals else None)


# ---------------------------------------------------------------------------
class HostDeviceBuffer:
    """One I/O tensor: pinned host array + device allocation."""

    def __init__(self, name, shape, dtype, cudart):
        self.name, self.shape, self.dtype = name, tuple(shape), dtype
        self.nbytes = int(np.prod(self.shape)) * np.dtype(dtype).itemsize
        self.dptr = _ck(cudart.cudaMalloc(self.nbytes))
        hptr = _ck(cudart.cudaHostAlloc(
            self.nbytes, cudart.cudaHostAllocDefault))
        # view the pinned allocation as a numpy array (no copy)
        import ctypes
        buf = (ctypes.c_byte * self.nbytes).from_address(hptr)
        self.host = np.frombuffer(buf, dtype=dtype).reshape(self.shape)
        self._hptr = hptr

    def h2d(self, cudart, stream):
        _ck(cudart.cudaMemcpyAsync(
            self.dptr, self._hptr, self.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, stream))

    def d2h(self, cudart, stream):
        _ck(cudart.cudaMemcpyAsync(
            self._hptr, self.dptr, self.nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, stream))


def allocate_buffers(engine, context, cudart):
    """Pinned-host + device buffers for every I/O tensor; addresses are
    registered with the context ONCE (stable addresses are also a CUDA-Graph
    requirement)."""
    import tensorrt as trt
    inputs, outputs = [], []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = context.get_tensor_shape(name)
        dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
        buf = HostDeviceBuffer(name, shape, dtype, cudart)
        context.set_tensor_address(name, int(buf.dptr))
        (inputs if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
         else outputs).append(buf)
    return inputs, outputs


# ---------------------------------------------------------------------------
class TRTRunner:
    """Single-stream, batch-1 latency runner with optional CUDA Graph."""

    def __init__(self, engine_path: str | Path, use_cuda_graph: bool = True,
                 profile_batch: int | None = None):
        import tensorrt as trt
        from cuda import cudart
        self.trt, self.cudart = trt, cudart

        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        t0 = time.perf_counter()
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(
            Path(engine_path).read_bytes())
        self.load_time_s = time.perf_counter() - t0

        self.context = self.engine.create_execution_context()
        # resolve dynamic shapes (multi-profile engines) before allocation
        name0 = self.engine.get_tensor_name(0)
        shp = list(self.engine.get_tensor_shape(name0))
        if -1 in shp:
            shp[0] = profile_batch or 1
            self.context.set_input_shape(name0, tuple(shp))

        self.stream = _ck(cudart.cudaStreamCreate())
        self.inputs, self.outputs = allocate_buffers(
            self.engine, self.context, cudart)

        self.graph_exec = None
        if use_cuda_graph:
            self._capture_graph()

    # -- zero-copy hook: fill this device pointer to skip the H2D memcpy ----
    @property
    def input_device_ptr(self):
        return self.inputs[0].dptr

    @property
    def input_host(self) -> np.ndarray:
        """Pinned input array — preprocess directly into it."""
        return self.inputs[0].host

    # ------------------------------------------------------------- capture
    def _capture_graph(self):
        cudart = self.cudart
        # TRT requires one real enqueue before capture (cuDNN/cuBLAS lazy init)
        self._enqueue_sequence()
        _ck(cudart.cudaStreamSynchronize(self.stream))
        _ck(cudart.cudaStreamBeginCapture(
            self.stream,
            cudart.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal))
        self._enqueue_sequence()
        graph = _ck(cudart.cudaStreamEndCapture(self.stream))
        try:    # CUDA 12 signature
            self.graph_exec = _ck(cudart.cudaGraphInstantiate(graph, 0))
        except TypeError:  # CUDA 11 signature
            self.graph_exec = _ck(cudart.cudaGraphInstantiate(graph, None, None, 0))
        print("[runner] CUDA Graph captured (H2D + engine + D2H = 1 launch)")

    def _enqueue_sequence(self):
        """The full async pipeline: copy-in -> execute -> copy-out."""
        for b in self.inputs:
            b.h2d(self.cudart, self.stream)
        ok = self.context.execute_async_v3(self.stream)
        if not ok:
            raise RuntimeError("enqueueV3 failed")
        for b in self.outputs:
            b.d2h(self.cudart, self.stream)

    # ------------------------------------------------------------ inference
    def run_inference_async(self):
        """Enqueue one inference; returns immediately (call synchronize())."""
        if self.graph_exec is not None:
            _ck(self.cudart.cudaGraphLaunch(self.graph_exec, self.stream))
        else:
            self._enqueue_sequence()

    def synchronize(self):
        _ck(self.cudart.cudaStreamSynchronize(self.stream))

    def infer(self, x: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Blocking convenience wrapper: optional host input -> outputs."""
        if x is not None:
            np.copyto(self.inputs[0].host, x.reshape(self.inputs[0].shape))
        self.run_inference_async()
        self.synchronize()
        return {b.name: b.host for b in self.outputs}

    def run_once_gpu_only(self):
        """Engine-only enqueue (no copies) for kernel-time measurement."""
        self.context.execute_async_v3(self.stream)
        self.synchronize()

    # ------------------------------------------------------------- teardown
    def close(self):
        cudart = self.cudart
        if self.graph_exec is not None:
            cudart.cudaGraphExecDestroy(self.graph_exec)
        for b in self.inputs + self.outputs:
            cudart.cudaFree(b.dptr)
            cudart.cudaFreeHost(b._hptr)
        cudart.cudaStreamDestroy(self.stream)
        del self.context, self.engine


# ---------------------------------------------------------------------------
class MultiStreamRunner:
    """N execution contexts on N streams over ONE deserialized engine.

    Weights are shared (single engine); each context owns its activations,
    stream, pinned buffers and CUDA graph. Round-robin submit() overlaps
    H2D of stream k+1 with compute of stream k — useful for multi-camera
    feeds; for pure single-image latency keep n_streams=1.
    """

    def __init__(self, engine_path, n_streams: int = 2, use_cuda_graph=True):
        self.workers = [TRTRunner(engine_path, use_cuda_graph)
                        for _ in range(n_streams)]
        self._i = 0

    def submit(self, x: np.ndarray):
        w = self.workers[self._i]
        self._i = (self._i + 1) % len(self.workers)
        np.copyto(w.inputs[0].host, x.reshape(w.inputs[0].shape))
        w.run_inference_async()
        return w                      # caller: w.synchronize() then read

    def close(self):
        for w in self.workers:
            w.close()
