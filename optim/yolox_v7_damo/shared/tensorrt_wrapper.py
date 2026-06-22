"""TensorRT FP16 engine wrapper — the whole graph becomes one tuned engine.

Elementary bricks being changed
-------------------------------
Where AMP only swaps the *dtype* of the conv/matmul kernels and CUDA Graphs only
collapse the *launch* mechanism, TensorRT rewrites the entire inference graph into
a single, hardware-tuned engine. Per elementary brick:

  * **Every Conv2d -> a tactic-tuned kernel.** TensorRT's auto-tuner times several
    candidate cuDNN / cutlass implementations *for this exact input shape* (1x3x640x640
    here) and bakes in the fastest one. The PyTorch baseline instead dispatches a
    single generic cuDNN algorithm chosen by a cheaper heuristic.
  * **Conv + BN + activation -> one fused "myelin" kernel.** TensorRT's internal
    kernel fuser folds the BatchNorm affine map and the following SiLU/ReLU directly
    into the convolution epilogue, so a 3-op block becomes a single kernel launch
    that reads the input once and writes the output once (no intermediate feature-map
    round-trips through GDDR). This is why TRT must see the *un-fused* graph — see
    "Why build from the baseline" below.
  * **Concat / element-wise ops -> folded into adjacent kernels** where the pattern
    matcher can, removing the standalone copy/add kernels and their memory traffic.
  * **Per-layer precision.** With the FP16 flag set, TensorRT runs each layer on the
    Turing **Tensor Cores** in FP16 where that is both supported and faster, and
    silently keeps FP32 for the few layers where FP16 would be slower or unstable
    (a per-layer choice the blanket `autocast` in AMPWrapper cannot make).
  * **One engine launch instead of hundreds of kernels.** The PyTorch eager graph
    issues one CPU->driver call per op; the engine issues essentially one launch for
    the whole network, so the per-kernel CPU launch overhead (~22% on YOLOX-m,
    ~33% on DAMO-YOLO) collapses to ~0 — the same overhead CUDA Graphs targets, but
    obtained as a side effect of the engine build.

Why build from the *baseline* model (NOT the AMP / fused / compiled one)
-----------------------------------------------------------------------
TensorRT does its OWN Conv+BN fusion, precision selection and graph optimization.
Feeding it a model we already mutated PyTorch-side is at best redundant and at worst
counter-productive: `fuse_conv_bn` has already turned every BatchNorm into an
`nn.Identity`, and `torch.compile`/AMP wrap the module — both *hide* the canonical
`Conv -> BN -> activation` pattern that TRT's matcher looks for. So each optimize.py
hands this wrapper a *fresh* `load_model()` (a pristine FP32 graph rebuilt from the
cached checkpoint), never the in-place-mutated `model`/`base` object from the
earlier stages.

Contract with the benchmark harness
------------------------------------
`utils.loop_bench.benchmark_inference` and `utils.coco_eval.evaluate_map` both call
`next(model.parameters()).device`, `model.eval()` and `model(x)` with a single FP32
tensor. A TensorRT engine is **not** an `nn.Module` and owns no parameters, so:
  * we register one tiny dummy `nn.Parameter` on the engine's device — that makes
    `next(self.parameters()).device` return the right device and `.eval()`/`.to()`
    no-op cleanly (there are no real sub-modules to toggle);
  * the input arrives FP32 and is fed to the engine FP32 (the engine does its FP16
    casting internally, exactly like AMP keeps the boundary FP32);
  * the output is recursively recast to FP32 before return, preserving container
    structure, so every downstream adapter sees the same dtypes as the baseline.

Output-structure caveat (read before trusting the mAP number)
-------------------------------------------------------------
An engine returns *raw tensors* (the ONNX graph outputs), not the original Python
structure. For YOLOX the baseline forward already returns a single tensor
`(B, n_anchors, 85)`, so `yolox_adapter` consumes the engine output directly. For
YOLOv7 (tuple) and DAMO-YOLO (`BoxList`, post-NMS) the engine cannot reproduce that
structure, so the imported adapter will not accept the raw output — the per-model
optimize.py records `mAP: null` with `mAP_status="skipped_output_format_mismatch"`
in that case. Latency timing is unaffected (it never inspects the output structure).

Engine caching
--------------
Building an engine costs minutes (auto-tuning). If `engine_cache_path` is given and a
serialized engine already exists there AND is newer than the model's `load.py`
(passed as `invalidate_if_newer_than`), the cached engine is deserialized in ~seconds
and the build is skipped. A changed `load.py` (different weights / preprocessing)
invalidates the cache. Caching covers the tensorrt-API path (a real serialized
`.trt`); for the torch_tensorrt path a best-effort AOT save is attempted and silently
skipped if the installed torch_tensorrt version does not support it.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch
import torch.nn as nn


def _to_float32(obj):
    """Recursively cast every Tensor in `obj` back to float32, preserving structure.

    Identical policy to AMPWrapper._to_float32 (kept local so this module does not
    import a private helper): tensors -> .float(); list/tuple/dict recursed with
    their type preserved; any other leaf (None, BoxList, ...) returned untouched.
    """
    if isinstance(obj, torch.Tensor):
        return obj.float()
    if isinstance(obj, (list, tuple)):
        cast = [_to_float32(o) for o in obj]
        return type(obj)(cast) if not isinstance(obj, tuple) else tuple(cast)
    if isinstance(obj, dict):
        return {k: _to_float32(v) for k, v in obj.items()}
    return obj


class TensorRTWrapper(nn.Module):
    """Compile `source_model` into a TensorRT FP16 engine; run it on every call.

    Parameters
    ----------
    source_model : nn.Module
        A PRISTINE baseline detector straight from `load_model()` — never the
        Conv+BN-fused / AMP-wrapped / torch.compiled object (see the module
        docstring "Why build from the baseline").
    example_input : torch.Tensor
        Representative input (1, 3, 640, 640). Fixes the engine's input shape and
        is the tracing sample for ONNX export.
    precision : str
        "fp16" (default) enables Tensor-Core FP16 kernels with FP32 fallback;
        "fp32" builds an FP32 engine (kernel-tactic tuning only, no precision change).
    workspace_size_gb : int
        Scratch memory (GB) TensorRT may use while picking tactics. 4 GB is safe on
        the 16 GB T4.
    engine_cache_path : str | Path | None
        Where to read/write the serialized engine. None disables caching.
    invalidate_if_newer_than : str | Path | None
        The model's `load.py`. A cached engine OLDER than this file is treated as
        stale and rebuilt. None disables the freshness check (cache used if present).

    Attributes set after construction (read by the per-model optimize.py)
    --------------------------------------------------------------------
    backend : str           "torch_tensorrt" | "tensorrt" — which path built it.
    engine_build_time_s : float   wall-clock build time (0.0 on a cache hit).
    engine_cache_hit : bool       True if a valid cached engine was loaded.
    """

    def __init__(
        self,
        source_model: nn.Module,
        example_input: torch.Tensor,
        precision: str = "fp16",
        workspace_size_gb: int = 4,
        engine_cache_path=None,
        invalidate_if_newer_than=None,
    ):
        super().__init__()
        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTWrapper requires CUDA (no GPU visible).")

        self.precision = precision.lower()
        self.workspace_size_gb = int(workspace_size_gb)
        self.cache_path = Path(engine_cache_path) if engine_cache_path else None
        self.device = example_input.device if example_input.is_cuda else torch.device("cuda")

        # Dummy parameter so next(self.parameters()).device works and .eval()/.to()
        # have something on the right device to move. NOT the source model — we do
        # not want its weights kept alive once the engine exists.
        self._dummy = nn.Parameter(torch.zeros(1, device=self.device), requires_grad=False)

        self._example = example_input.detach().to(self.device).contiguous().float()
        self.backend = None
        self.engine_build_time_s = 0.0
        self.engine_cache_hit = False

        # torch_tensorrt path state
        self._trt_module = None
        # tensorrt-API path state
        self._engine = None
        self._context = None
        self._trt = None  # the imported tensorrt module (kept for runtime calls)

        source_model.eval()

        # 1) Try a valid cache first (cheapest path).
        if self._try_load_cache(invalidate_if_newer_than):
            self.engine_cache_hit = True
            return

        # 2) Build. Prefer torch_tensorrt.compile; fall back to ONNX + tensorrt API.
        t0 = time.perf_counter()
        try:
            self._build_torch_tensorrt(source_model)
            self.backend = "torch_tensorrt"
        except Exception as e_ttrt:  # noqa: BLE001 — fall back to the ONNX path
            print(f"  torch_tensorrt path unavailable/failed ({e_ttrt!r}); "
                  f"falling back to ONNX -> tensorrt API")
            self._build_from_onnx(source_model)
            self.backend = "tensorrt"
        self.engine_build_time_s = time.perf_counter() - t0

        # 3) Persist the freshly built engine for next time.
        self._save_cache()

    # ------------------------------------------------------------------ caching
    def _cache_is_fresh(self, path: Path, invalidate_if_newer_than) -> bool:
        if not path.exists():
            return False
        if invalidate_if_newer_than is None:
            return True
        ref = Path(invalidate_if_newer_than)
        if not ref.exists():
            return True  # cannot compare; trust the cache
        return path.stat().st_mtime >= ref.stat().st_mtime

    def _try_load_cache(self, invalidate_if_newer_than) -> bool:
        """Return True if a valid cached engine was loaded into this wrapper."""
        if self.cache_path is None:
            return False
        # tensorrt-API serialized engine (.trt)
        trt_path = self.cache_path
        ep_path = self.cache_path.with_suffix(self.cache_path.suffix + ".ep")
        try:
            if self._cache_is_fresh(trt_path, invalidate_if_newer_than):
                import tensorrt as trt  # noqa: PLC0415
                self._trt = trt
                logger = trt.Logger(trt.Logger.WARNING)
                runtime = trt.Runtime(logger)
                self._engine = runtime.deserialize_cuda_engine(trt_path.read_bytes())
                if self._engine is None:
                    return False
                self._context = self._engine.create_execution_context()
                self.backend = "tensorrt"
                print(f"  engine cache HIT (tensorrt): {trt_path}")
                return True
        except Exception as e:  # noqa: BLE001 — corrupt/incompatible cache -> rebuild
            print(f"  cache load (tensorrt) failed ({e!r}); will rebuild")
        try:
            if self._cache_is_fresh(ep_path, invalidate_if_newer_than):
                import torch_tensorrt  # noqa: PLC0415
                self._trt_module = torch.export.load(str(ep_path)).module()
                self.backend = "torch_tensorrt"
                print(f"  engine cache HIT (torch_tensorrt): {ep_path}")
                return True
        except Exception as e:  # noqa: BLE001
            print(f"  cache load (torch_tensorrt) failed ({e!r}); will rebuild")
        return False

    def _save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if self.backend == "tensorrt" and self._engine is not None:
                self.cache_path.write_bytes(self._engine.serialize())
                print(f"  saved engine cache -> {self.cache_path}")
            elif self.backend == "torch_tensorrt" and self._trt_module is not None:
                import torch_tensorrt  # noqa: PLC0415
                ep_path = self.cache_path.with_suffix(self.cache_path.suffix + ".ep")
                # AOT export of the compiled module (API differs across versions).
                torch_tensorrt.save(self._trt_module, str(ep_path), inputs=[self._example])
                print(f"  saved engine cache -> {ep_path}")
        except Exception as e:  # noqa: BLE001 — caching is best-effort, never fatal
            print(f"  engine cache save skipped ({e!r}); next run will rebuild")

    # ----------------------------------------------------------- torch_tensorrt
    def _enabled_precisions(self):
        if self.precision == "fp16":
            return {torch.float16, torch.float32}  # FP16 with FP32 fallback
        return {torch.float32}

    def _build_torch_tensorrt(self, source_model: nn.Module) -> None:
        """Compile via torch_tensorrt's dynamo path (preferred when installed)."""
        import torch_tensorrt  # noqa: PLC0415 — lazy: may not be installed
        self._trt_module = torch_tensorrt.compile(
            source_model,
            ir="dynamo",
            inputs=[self._example],
            enabled_precisions=self._enabled_precisions(),
            workspace_size=self.workspace_size_gb * (1 << 30),
            truncate_long_and_double=True,
        )
        # Force the lazy build + a smoke run so any tracing/build failure surfaces
        # here (inside the try/except) rather than later in the benchmark loop.
        with torch.no_grad():
            _ = self._trt_module(self._example)
        torch.cuda.synchronize()

    # ------------------------------------------------------- ONNX + tensorrt API
    def _export_onnx(self, source_model: nn.Module, onnx_path: Path) -> None:
        """Trace `source_model(example_input)` to ONNX (opset 17, static shapes)."""
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(
                source_model,
                self._example,
                str(onnx_path),
                opset_version=17,
                input_names=["images"],
                do_constant_folding=True,
                dynamo=False,  # the legacy tracer is the robust path for these graphs
            )

    def _build_from_onnx(self, source_model: nn.Module) -> None:
        """Fallback: export ONNX, then build a serialized engine via the TRT API."""
        import tensorrt as trt  # noqa: PLC0415 — lazy import
        self._trt = trt

        cache_dir = self.cache_path.parent if self.cache_path else Path(".")
        onnx_path = cache_dir / "_export_tmp.onnx"
        try:
            self._export_onnx(source_model, onnx_path)

            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            # Network-creation flags differ by TensorRT major: TRT 7/8 need the
            # EXPLICIT_BATCH flag to leave the (now-gone) implicit-batch mode; TRT 10
            # removed implicit batch entirely (create_network() is explicit-batch
            # already) and TRT 11 DROPPED EXPLICIT_BATCH from the enum -- so the old
            # `1 << int(NetworkDefinitionCreationFlag.EXPLICIT_BATCH)` raised
            # AttributeError on the Colab TRT-11 wheel and aborted every engine build.
            # hasattr keeps it correct on TRT 8 / 10 / 11 alike.
            ncf = trt.NetworkDefinitionCreationFlag
            flags = (1 << int(ncf.EXPLICIT_BATCH)) if hasattr(ncf, "EXPLICIT_BATCH") else 0
            network = builder.create_network(flags)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(onnx_path.read_bytes()):
                errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"ONNX parse failed: {errs}")

            # The builder-config factory is `create_builder_config()` on EVERY TensorRT
            # Python release (7/8/10) -- there is no `create_config()`. Using the wrong
            # name raised AttributeError here and aborted every ONNX-fallback engine
            # build (the torch_tensorrt path already fails on YOLOX/YOLOv7's in-forward
            # attribute mutation, so this fallback is the ONLY path that can succeed).
            config = builder.create_builder_config()
            # set_memory_pool_limit (TRT 8.4+); fall back to the deprecated attr if absent.
            try:
                config.set_memory_pool_limit(
                    trt.MemoryPoolType.WORKSPACE, self.workspace_size_gb * (1 << 30)
                )
            except AttributeError:  # very old TRT
                config.max_workspace_size = self.workspace_size_gb * (1 << 30)
            # FP16 selection lever (weakly-typed networks, TRT 8/10). `BuilderFlag.FP16`
            # *permits* the tactic-picker to choose Tensor-Core FP16 kernels; without it
            # the engine stays FP32. Both this flag AND the platform_has_fast_fp16 query
            # were REMOVED in TRT 11 (strongly-typed-only: precision comes from the ONNX
            # dtypes, not a flag) -- so requirements-tensorrt.txt pins `tensorrt<11` to keep
            # this path valid. If a TRT 11+ wheel still slips in, fail LOUDLY here rather
            # than silently building an FP32 engine mislabeled "fp16".
            if self.precision == "fp16":
                fp16_flag = getattr(trt.BuilderFlag, "FP16", None)
                if fp16_flag is None:
                    raise RuntimeError(
                        "BuilderFlag.FP16 is absent -- this is a strongly-typed-only "
                        "TensorRT (11+). Pin `tensorrt<11` (requirements-tensorrt.txt), or "
                        "build a strongly-typed FP16 ONNX for this wheel."
                    )
                # platform_has_fast_fp16 is gone on TRT 10/11 -> default True (FP16 is fast
                # on every Turing+ GPU, the T4 included).
                if getattr(builder, "platform_has_fast_fp16", True):
                    config.set_flag(fp16_flag)

            # build_serialized_network (TRT 8.x+) returns the serialized engine directly.
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("TensorRT build_serialized_network returned None")
            runtime = trt.Runtime(logger)
            self._engine = runtime.deserialize_cuda_engine(serialized)
            self._context = self._engine.create_execution_context()
        finally:
            # The ONNX (+ any *.onnx.data external-data sidecar) is a build
            # intermediate, never a deliverable -> always remove it, even if the build
            # above raised. Otherwise a failed export/parse (e.g. DAMO's in-forward NMS
            # blocking export) leaves a fat .onnx in results/yolo/optimized/<model>/,
            # which then bloats the deliverable zip.
            for stale in cache_dir.glob("_export_tmp.onnx*"):
                try:
                    stale.unlink()
                except OSError:
                    pass

    # --------------------------------------------------------------- inference
    def _run_engine(self, x: torch.Tensor):
        """Execute the tensorrt-API engine with the name-based (TRT 8.5+/10) API.

        Binds the FP32 input, allocates output tensors from the engine's declared
        output shapes/dtypes, runs `execute_async_v3`, and returns the
        output tensor (single) or a tuple (multiple), in declaration order.
        """
        trt = self._trt
        eng, ctx = self._engine, self._context
        x = x.to(self.device).contiguous()

        _TRT_TO_TORCH = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT32: torch.int32,
        }
        if hasattr(trt.DataType, "INT64"):
            _TRT_TO_TORCH[trt.DataType.INT64] = torch.int64

        outputs, out_bufs = [], {}
        for i in range(eng.num_io_tensors):
            name = eng.get_tensor_name(i)
            if eng.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                ctx.set_input_shape(name, tuple(x.shape))
                ctx.set_tensor_address(name, x.data_ptr())
            else:
                shape = tuple(ctx.get_tensor_shape(name))
                dtype = _TRT_TO_TORCH.get(eng.get_tensor_dtype(name), torch.float32)
                buf = torch.empty(shape, dtype=dtype, device=self.device)
                out_bufs[name] = buf
                outputs.append(buf)
                ctx.set_tensor_address(name, buf.data_ptr())

        stream = torch.cuda.current_stream()
        ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def forward(self, x: torch.Tensor):
        with torch.no_grad():
            if self.backend == "torch_tensorrt":
                out = self._trt_module(x.to(self.device))
            else:
                out = self._run_engine(x)
        # Recast to FP32 so downstream adapters are dtype-stable vs the baseline.
        return _to_float32(out)


if __name__ == "__main__":
    # Smoke check on YOLOX-m: baseline vs TensorRT FP16 engine.
    import torch

    from models.yolo_x_v7_damo.yolox_m.load import load_model
    from utils.loop_bench import benchmark_inference

    model = load_model()
    device = next(model.parameters()).device
    x = torch.randn(1, 3, 640, 640, device=device)

    base = benchmark_inference(model, x, n_warmup=50, n_iters=300)
    trt_model = TensorRTWrapper(load_model(), x, precision="fp16")  # fresh load!
    trt = benchmark_inference(trt_model, x, n_warmup=50, n_iters=300)

    print(f"FP32 mean: {base['mean_ms']:.3f} ms  ({base['fps']:.1f} FPS)")
    print(f"TRT  mean: {trt['mean_ms']:.3f} ms  ({trt['fps']:.1f} FPS)  "
          f"[{trt_model.backend}, build {trt_model.engine_build_time_s:.1f}s, "
          f"cache_hit={trt_model.engine_cache_hit}]")
    print(f"speedup: {base['mean_ms'] / trt['mean_ms']:.2f}x")
