"""build_tensorrt_engine() — ONNX -> serialized .engine, fully tuned.

Build-time levers (each pays for itself at inference):

  * EXPLICIT BATCH network         — shape-static graph => shape-specialized
                                     kernels and CUDA-Graph-safe execution
  * FP16 builder flag              — Tensor-Core kernels wherever the tactic
                                     timer measures a win; TRT does the
                                     per-layer FP16-vs-FP32 choice the FP32
                                     study did by hand per brick, but with
                                     measured tactics instead of autocast
  * per-layer FP32 fallback        — OBEY precision constraints on layers
                                     matching FP16_FALLBACK_PATTERNS (used
                                     only if FP16 mAP drop > tolerance)
  * INT8 + entropy calibration     — optional; FP16 fallback retained so
                                     layers that regress in INT8 stay FP16
  * builder_optimization_level=5   — exhaustive tactic search (build-time
                                     cost only)
  * tactic sources                 — JIT/edge-mask conv tactics on; cuBLAS/
                                     cuDNN kept where the TRT version still
                                     offers them
  * timing cache (persisted)       — tactic timings reused across builds:
                                     rebuilds drop from minutes to seconds
                                     and tactic choice becomes deterministic
                                     (reproducible engines)
  * workspace = 8 GB               — never reject a fast tactic for memory
  * optimization profiles          — static (1,3,640,640)x3 for the latency
                                     engine; optional 1..8 dynamic profile
  * engine cache (.engine reuse)   — deserialization (~100 ms) instead of a
                                     full rebuild on every process start
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import numpy as np

from . import config as C


# ----------------------------------------------------------------- calibrator
def make_int8_calibrator(image_paths, cache_file: Path, imgsz: int = C.IMG_SIZE,
                         n_images: int = 512):
    """Entropy calibrator streaming letterboxed COCO images (pinned-free,
    simple device buffer). The calibration cache is persisted so INT8
    rebuilds skip calibration entirely."""
    import tensorrt as trt
    from cuda import cudart

    from .preprocess import letterbox_chw

    class _Calib(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.paths = list(image_paths)[:n_images]
            self.idx = 0
            self.nbytes = 1 * 3 * imgsz * imgsz * 4
            _, self.dptr = cudart.cudaMalloc(self.nbytes)
            self.cache = Path(cache_file)

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.idx >= len(self.paths):
                return None
            x, _, _ = letterbox_chw(self.paths[self.idx], imgsz)
            self.idx += 1
            x = np.ascontiguousarray(x, dtype=np.float32)
            cudart.cudaMemcpy(self.dptr, x.ctypes.data, self.nbytes,
                              cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
            return [int(self.dptr)]

        def read_calibration_cache(self):
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache):
            self.cache.write_bytes(cache)

    return _Calib()


# -------------------------------------------------------------------- helpers
def _onnx_fingerprint(onnx_path: Path) -> str:
    return hashlib.sha256(onnx_path.read_bytes()).hexdigest()[:12]


def _set_tactic_sources(cfg, trt):
    """Restrict tactics to TensorRT's own kernels (EDGE_MASK / JIT conv).

    The external cuBLAS / cuBLAS-LT / cuDNN tactic sources are deprecated in
    TensorRT 10 and make the builder dlopen those libraries at build time.
    When the installed TRT wheel was built against a different cuBLAS/cuDNN
    than the host actually provides (e.g. TRT 10.9 wants cuDNN 8 but the box
    has cuDNN 9, or a cu13 wheel on a CUDA-12 host), every tactic that needs
    them fails and the whole engine build aborts with "all backend strategies
    failed". TRT's native kernels cover the YOLO conv stack fully, so we omit
    the external sources for portability."""
    mask = 0
    for src in ("EDGE_MASK_CONVOLUTIONS", "JIT_CONVOLUTIONS"):
        if hasattr(trt.TacticSource, src):
            mask |= 1 << int(getattr(trt.TacticSource, src))
    if mask:
        try:
            cfg.set_tactic_sources(mask)
        except Exception:
            pass


def _apply_fp32_fallback(network, trt, patterns):
    """Force layers whose names match `patterns` to FP32 (OBEY)."""
    forced = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if any(p.lower() in layer.name.lower() for p in patterns):
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            forced += 1
    return forced


# ----------------------------------------------------------------------- build
def build_tensorrt_engine(onnx_path: Path,
                          engine_path: Path | None = None,
                          fp16: bool = True,
                          int8: bool = False,
                          calibrator=None,
                          dynamic_profile: tuple | None = None,
                          fp32_fallback_patterns=None,
                          strongly_typed: bool = False,
                          workspace_gb: int = C.WORKSPACE_GB,
                          force_rebuild: bool = False) -> Path:
    """Build (or reuse) a TensorRT engine.

    dynamic_profile: ((minB,optB,maxB)) e.g. (1, 1, 8) — adds a second
    optimization profile for batch-dynamic ONNX inputs. The default latency
    engine is fully static: min = opt = max = (1, 3, 640, 640).
    """
    import tensorrt as trt

    onnx_path = Path(onnx_path)
    tag = "int8" if int8 else ("fp16" if fp16 else "fp32")
    engine_path = Path(engine_path or
                       C.ENGINE_DIR / f"{onnx_path.stem}_{tag}.engine")

    # ---------------- engine cache: reuse if ONNX unchanged -----------------
    fp = _onnx_fingerprint(onnx_path)
    meta = engine_path.with_suffix(".meta")
    if engine_path.exists() and not force_rebuild and \
            meta.exists() and meta.read_text().strip() == fp:
        print(f"[trt] engine cache hit -> {engine_path.name}")
        return engine_path

    # Capturing logger: prints WARNING+ exactly like trt.Logger(WARNING), but
    # also records ERROR / INTERNAL_ERROR text. build_serialized_network()
    # returns None on failure WITHOUT raising — the reason only ever appears
    # in the TRT log, so we keep it and surface it in the exception below.
    class _CaptureLogger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.errors = []
            self._print_below = int(trt.ILogger.Severity.WARNING)
            self._err_at = int(trt.ILogger.Severity.ERROR)

        def log(self, severity, msg):
            sev = int(severity)
            if sev <= self._err_at:                  # ERROR + INTERNAL_ERROR
                self.errors.append(str(msg))
            if sev <= self._print_below:             # WARNING + more severe
                print(f"[TRT-{severity.name}] {msg}")

    logger = _CaptureLogger()
    trt.init_libnvinfer_plugins(logger, "")          # registers EfficientNMS_TRT
    builder = trt.Builder(logger)

    flags = 0
    if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    if strongly_typed and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)

    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed for {onnx_path}:\n{errs}")

    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE,
                              workspace_gb << 30)
    if hasattr(cfg, "builder_optimization_level"):
        cfg.builder_optimization_level = C.BUILDER_OPT_LEVEL
    _set_tactic_sources(cfg, trt)

    # ---------------- precision --------------------------------------------
    # TensorRT < 11 ("weak typing"): precision is opted in with builder flags
    # (FP16/INT8) + per-layer overrides + implicit INT8 calibration. TensorRT
    # 11 REMOVED all of that: the per-precision BuilderFlag values (FP16, INT8,
    # BF16, FP8, OBEY_PRECISION_CONSTRAINTS, ...), ILayer.precision /
    # .set_output_type, and the implicit IInt8Calibrator surface are gone.
    # Every 11.x network is STRONGLY TYPED by default and precision must be
    # baked into the ONNX graph dtypes (e.g. via ModelOpt AutoCast) with
    # explicit Q/DQ for INT8. This pipeline targets the weak-typing API, so
    # requirements.txt pins tensorrt<11. The guards below degrade gracefully
    # (and say so) instead of dying on an opaque AttributeError under 11.x.
    # NOTE: builder.platform_has_fast_fp16 / _int8 were dropped on Volta+
    # (the query is meaningless there), so probe defensively, default True.
    fast_fp16 = bool(getattr(builder, "platform_has_fast_fp16", True))
    fast_int8 = bool(getattr(builder, "platform_has_fast_int8", True))
    weak_typing = hasattr(trt.BuilderFlag, "FP16")   # True on 10.x, False on 11.x

    def _flag(name: str):
        # weak-typing flags are UPPER_CASE in every TRT that still has them;
        # returns None if the flag was removed (TRT 11+).
        return getattr(trt.BuilderFlag, name, None)

    if strongly_typed or not weak_typing:
        if not weak_typing:
            print(f"[trt] TensorRT {trt.__version__}: precision BuilderFlags "
                  f"were removed in 11.x -> building a STRONGLY-TYPED engine "
                  f"(precision is taken from the ONNX graph dtypes). For "
                  f"explicit FP16/INT8 control, pin tensorrt<11 or pre-cast "
                  f"the ONNX with ModelOpt AutoCast.")
        # strongly typed: graph dtypes rule, nothing to set on the config
    else:
        if fp16 and fast_fp16:
            cfg.set_flag(_flag("FP16"))
        if int8 and fast_int8:
            cfg.set_flag(_flag("INT8"))
            if fp16 and fast_fp16:
                cfg.set_flag(_flag("FP16"))           # FP16 fallback inside INT8
            if calibrator is not None:
                cfg.int8_calibrator = calibrator
        if fp32_fallback_patterns:
            cfg.set_flag(_flag("OBEY_PRECISION_CONSTRAINTS"))
            n = _apply_fp32_fallback(network, trt, fp32_fallback_patterns)
            print(f"[trt] forced {n} layers to FP32 "
                  f"(patterns={fp32_fallback_patterns})")

    # ---------------- optimization profiles --------------------------------
    inp = network.get_input(0)
    if -1 in tuple(inp.shape):                       # batch-dynamic ONNX
        minB, optB, maxB = dynamic_profile or (1, 1, 8)
        prof = builder.create_optimization_profile()
        h = w = C.IMG_SIZE
        prof.set_shape(inp.name, (minB, 3, h, w), (optB, 3, h, w), (maxB, 3, h, w))
        cfg.add_optimization_profile(prof)
        print(f"[trt] dynamic profile batch {minB}/{optB}/{maxB}")

    # ---------------- persisted timing cache -------------------------------
    # ignore_mismatch=True: a cache written by a different TRT/CUDA build is
    # discarded instead of failing the build. A corrupt cache file is caught
    # and the build proceeds from an empty cache.
    tc_path = C.CACHE_DIR / "trt_timing.cache"
    try:
        seed = tc_path.read_bytes() if tc_path.exists() else b""
        tcache = cfg.create_timing_cache(seed)
        cfg.set_timing_cache(tcache, ignore_mismatch=True)
    except Exception as ex:
        print(f"[trt] timing cache ignored ({ex.__class__.__name__}: {ex}); "
              f"building from an empty cache")
        cfg.set_timing_cache(cfg.create_timing_cache(b""), ignore_mismatch=True)

    print(f"[trt] building {engine_path.name} "
          f"(fp16={fp16} int8={int8} strongly_typed={strongly_typed} "
          f"opt_level={getattr(cfg, 'builder_optimization_level', 'n/a')}) ...")
    t0 = time.perf_counter()
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        detail = ("\n  " + "\n  ".join(logger.errors[-12:])) if getattr(
            logger, "errors", None) else (
            " no ERROR-level message was captured — rebuild with "
            "trt.Logger(trt.Logger.VERBOSE) for the full tactic log")
        raise RuntimeError(
            f"TensorRT build of {engine_path.name} failed "
            f"(fp16={fp16} int8={int8}). TensorRT reported:{detail}")
    dt = time.perf_counter() - t0

    engine_path.write_bytes(blob)
    meta.write_text(fp)
    tc_path.write_bytes(memoryview(cfg.get_timing_cache().serialize()))
    print(f"[trt] built in {dt:.1f}s -> {engine_path} "
          f"({engine_path.stat().st_size / 1e6:.1f} MB); timing cache updated")
    return engine_path
