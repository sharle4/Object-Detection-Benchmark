"""TensorRT smoke test / diagnostic (notebook 05 optC-trt-smoke cell).

Walks the EXACT optim.yolox_v7_damo.shared.tensorrt_wrapper code path for ONE model (yolox_m,
the smallest) one boundary at a time and stops at the first failure, printing the full
traceback inline — so you can see WHERE the TRT stage dies without downloading the JSON
that run_all_optimizations buries the traceback in. Then STEP 6 surfaces DAMO-YOLO's TRT
failure (the BoxList head) and re-attempts its ONNX export live.

Fast by design: only the minutes-long engine AUTO-TUNING (STEP 5 / 6b build) is gated
off by default. Set the env var TRT_SMOKE_FULL_BUILD=1 to also time the full FP16 build.
Uses torch.randn input (shape is all ONNX/TRT need) so it needs no COCO data / Drive.

Install the standalone `tensorrt` (+ onnx) before running (the notebook cell does the
`!pip install "tensorrt<11" onnx` for you).

Run from the Colab project root:
    python utils/notebooks/scripts/run_trt_smoke.py
    TRT_SMOKE_FULL_BUILD=1 python utils/notebooks/scripts/run_trt_smoke.py
"""
from __future__ import annotations

import importlib.metadata as md
import inspect
import os
import sys
import traceback
from pathlib import Path

import torch


def _project_root() -> Path:
    env = os.environ.get("PROJECT_ROOT")
    if env and Path(env).exists():
        return Path(env)
    colab = Path("/content/project-dsai")
    if colab.exists():
        return colab
    return Path(__file__).resolve().parents[3]


PROJECT_ROOT = _project_root()
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RUN_FULL_BUILD = os.environ.get("TRT_SMOKE_FULL_BUILD", "0").lower() in ("1", "true", "yes")


def _ver(dist):
    try:
        return md.version(dist)
    except Exception:  # noqa: BLE001
        return "NOT INSTALLED"


def _step(name):
    print("\n" + "=" * 72 + f"\n[{name}]\n" + "=" * 72)


def _yolox_walk():
    """STEP 0-5 + VERDICT: the yolox_m boundary walk. Returns the first failing step."""
    state = {"first_failure": None}

    def _fail(step, exc):
        if state["first_failure"] is None:
            state["first_failure"] = step
        print(f"  -> FAIL ({type(exc).__name__}): {exc}")
        traceback.print_exc()

    # === STEP 0: environment + the universal-failure probes ===================
    _step("0  environment")
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"
    print(f"  torch         : {torch.__version__}")
    print(f"  torchvision   : {_ver('torchvision')}")
    print(f"  cuda          : {torch.cuda.is_available()}  ({dev_name})")
    print(f"  tensorrt      : {_ver('tensorrt')}")
    print(f"  torch_tensorrt: {_ver('torch-tensorrt')}  (expected NOT INSTALLED -> ONNX path)")
    print(f"  onnx          : {_ver('onnx')}")

    has_dynamo = "dynamo" in inspect.signature(torch.onnx.export).parameters
    print(f"\n  torch.onnx.export accepts `dynamo=` : {has_dynamo}"
          + ("" if has_dynamo else "   <-- !! wrapper passes dynamo=False; THIS torch REJECTS it"))
    try:
        import tensorrt as trt
        has_eb = hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
        print(f"  tensorrt import OK (v{trt.__version__}); EXPLICIT_BATCH present: {has_eb}")
    except Exception as e:  # noqa: BLE001
        print(f"  tensorrt import FAILED: {e!r}   <-- the wrapper's ONNX path needs it")
    try:
        import tensorrt as trt
        _b = trt.Builder(trt.Logger(trt.Logger.WARNING))
        _has = hasattr(_b, "platform_has_fast_fp16")
        print(f"  trt.Builder.platform_has_fast_fp16 present: {_has}"
              + ("" if _has else "   <-- !! REMOVED on this wheel; wrapper will AttributeError"))
        del _b
    except Exception as e:  # noqa: BLE001
        print(f"  Builder probe skipped: {e!r}")

    # === STEP 1: load the pristine FP32 baseline (yolox_m) ====================
    _step("1  load_model(yolox_m) + example input (1,3,640,640)")
    model = x = None
    try:
        from models.yolo_x_v7_damo.yolox_m.load import load_model
        model = load_model().eval()
        dev = next(model.parameters()).device
        x = torch.randn(1, 3, 640, 640, device=dev).contiguous().float()
        print(f"  -> OK   model on {dev}, input {tuple(x.shape)} {x.dtype}")
    except Exception as e:  # noqa: BLE001
        _fail("1 load_model", e)

    # === STEP 2: ONNX export -- exact replica of tensorrt_wrapper._export_onnx =
    _step("2  torch.onnx.export(..., opset=17, dynamo=False)   [the suspected break]")
    onnx_path = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized" / "_smoke_export.onnx"
    onnx_ok = False
    if model is not None:
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with torch.no_grad():
                torch.onnx.export(model, x, str(onnx_path), opset_version=17,
                                  input_names=["images"], do_constant_folding=True,
                                  dynamo=False)
            onnx_ok = True
            print(f"  -> OK   wrote {onnx_path.name} ({onnx_path.stat().st_size/1e6:.1f} MB)")
        except Exception as e:  # noqa: BLE001
            _fail("2 onnx_export", e)
            if isinstance(e, TypeError) and "dynamo" in str(e):
                print("\n  retrying the SAME export WITHOUT the dynamo= kwarg ...")
                try:
                    with torch.no_grad():
                        torch.onnx.export(model, x, str(onnx_path), opset_version=17,
                                          input_names=["images"], do_constant_folding=True)
                    onnx_ok = True
                    print(f"  -> OK without dynamo=  ({onnx_path.stat().st_size/1e6:.1f} MB)")
                    print("  ===> CONFIRMED: the ONLY problem is `dynamo=False` in "
                          "tensorrt_wrapper._export_onnx; this torch predates that kwarg.")
                except Exception as e2:  # noqa: BLE001
                    _fail("2 onnx_export(no dynamo)", e2)

    # === STEP 3: parse ONNX into a TRT network -- replica of _build_from_onnx ==
    _step("3  TensorRT OnnxParser.parse(...)   [fast; no auto-tuning]")
    builder = network = logger = None
    if onnx_ok:
        try:
            import tensorrt as trt
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            ncf = trt.NetworkDefinitionCreationFlag
            flags = (1 << int(ncf.EXPLICIT_BATCH)) if hasattr(ncf, "EXPLICIT_BATCH") else 0
            network = builder.create_network(flags)
            parser = trt.OnnxParser(network, logger)
            if not parser.parse(onnx_path.read_bytes()):
                errs = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
                raise RuntimeError(f"ONNX parse failed: {errs}")
            print(f"  -> OK   parsed ({network.num_layers} layers, "
                  f"{network.num_inputs} in / {network.num_outputs} out)")
        except Exception as e:  # noqa: BLE001
            _fail("3 trt_parse", e)
    else:
        print("  -> SKIPPED (no ONNX file from step 2)")

    # === STEP 4: build the BuilderConfig + set the FP16 flag  [INSTANT] ========
    _step("4  create_builder_config + set FP16 flag   [instant; the real break]")
    config = None
    if network is not None:
        try:
            import tensorrt as trt
            config = builder.create_builder_config()
            try:
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
                print("  set_memory_pool_limit(WORKSPACE, 4GB) OK")
            except AttributeError:
                config.max_workspace_size = 4 << 30
                print("  set_memory_pool_limit absent -> used legacy max_workspace_size")
            has_phf16 = hasattr(builder, "platform_has_fast_fp16")
            print(f"  builder.platform_has_fast_fp16 present: {has_phf16}")
            if not has_phf16:
                b_cands = [a for a in dir(builder) if "fp16" in a.lower() or "platform_has" in a.lower()]
                c_cands = [a for a in dir(config) if "fp16" in a.lower()]
                print(f"     <-- !! MISSING on this TRT wheel ({_ver('tensorrt')}).")
                print(f"         builder attrs mentioning fp16/platform_has: {b_cands or 'NONE'}")
                print(f"         config  attrs mentioning fp16             : {c_cands or 'NONE'}")
                print("         FIX: guard the read with getattr(..., True) or set "
                      "BuilderFlag.FP16 unconditionally.")
            if getattr(builder, "platform_has_fast_fp16", True):
                config.set_flag(trt.BuilderFlag.FP16)
                print("  -> OK   FP16 flag set on the BuilderConfig")
        except Exception as e:  # noqa: BLE001
            _fail("4 builder_config", e)
    else:
        print("  -> SKIPPED (no parsed network from step 3)")

    # === STEP 5: (optional, SLOW) build the FP16 engine + deserialize =========
    _step("5  build_serialized_network (FP16)   [SLOW -- gated by TRT_SMOKE_FULL_BUILD]")
    if RUN_FULL_BUILD and config is not None:
        try:
            import time
            import tensorrt as trt
            t0 = time.perf_counter()
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("build_serialized_network returned None")
            engine = trt.Runtime(logger).deserialize_cuda_engine(serialized)
            print(f"  -> OK   engine built in {time.perf_counter()-t0:.1f}s, "
                  f"{engine.num_io_tensors} IO tensors")
        except Exception as e:  # noqa: BLE001
            _fail("5 engine_build", e)
    else:
        print("  -> SKIPPED (set TRT_SMOKE_FULL_BUILD=1 to run the full build)")

    for stale in onnx_path.parent.glob("_smoke_export.onnx*"):
        try:
            stale.unlink()
        except OSError:
            pass

    _step("VERDICT")
    if state["first_failure"] is None:
        print("  All fast boundaries passed (incl. the BuilderConfig + FP16 flag). If\n"
              "  run_all_optimizations still fails, the error is in the gated engine build\n"
              "  (set TRT_SMOKE_FULL_BUILD=1) or in mAP / output-structure handling.")
    else:
        print(f"  FIRST failing boundary: {state['first_failure']}")
        print("  ^ read its traceback above -- that is where every model's TRT stage dies.")
    return state["first_failure"]


def _damo_diagnosis():
    """STEP 6: surface DAMO-YOLO's stored TRT failure_reason + re-attempt ONNX export live."""
    import json as _json
    _step("6  DAMO-YOLO TRT failure diagnosis")
    damo_verdict = "DAMO-YOLO TRT: (diagnosis did not complete)"

    dj = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized" / "damo_yolo_m.json"
    if dj.exists():
        try:
            payload = _json.loads(dj.read_text())
            trt = next((s for s in payload.get("optimizations", [])
                        if s.get("stage") == "tensorrt_fp16"), None)
            if trt is None:
                print("  damo_yolo_m.json has no tensorrt_fp16 stage yet (optimize not run?)")
            else:
                print(f"  stored status     : {trt.get('status')}")
                print(f"  stored mAP_status : {trt.get('mAP_status')}")
                fr = trt.get("failure_reason")
                if fr:
                    print("  stored failure_reason (last lines of the captured traceback):")
                    print("  " + "\n  ".join(str(fr).splitlines()[-25:]))
                else:
                    print("  no failure_reason recorded (the stage may have succeeded).")
        except Exception as e:  # noqa: BLE001
            print(f"  could not parse {dj.name}: {e!r}")
    else:
        print(f"  {dj} not found -- run Option C (run_all_optimizations) first to capture it.")

    _step("6a  torch.onnx.export(damo_yolo_m, opset=17)   [fix validation: head.nms=False]")
    damo_onnx = PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized" / "_damo_smoke_export.onnx"
    damo_onnx.parent.mkdir(parents=True, exist_ok=True)
    damo_export_ok = False
    try:
        from models.yolo_x_v7_damo.damo_yolo_m.load import load_model as damo_load
        damo_model = damo_load().eval()
        # THE FIX (mirrors optim/yolo/damo_yolo_m/optimize.py::_tensorrt_stage and
        # DAMO's own tools/converter.py): with head.nms=True the eval forward returns a
        # BoxList that the TorchScript ONNX tracer cannot flatten ("unsupported type:
        # BoxList"). nms=False makes forward_eval return early on raw tensors
        # `return cls_scores, bbox_preds`, which ONNX exports cleanly. A FAILURE here
        # now means the fix regressed (or upstream renamed the flag), not the old break.
        damo_model.head.nms = False
        ddev = next(damo_model.parameters()).device
        dx = torch.randn(1, 3, 640, 640, device=ddev).contiguous().float()
        print(f"  model on {ddev}, input {tuple(dx.shape)} {dx.dtype}  (head.nms=False)")
        ekw = dict(opset_version=17, input_names=["images"], do_constant_folding=True)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            ekw["dynamo"] = False
        with torch.no_grad():
            torch.onnx.export(damo_model, dx, str(damo_onnx), **ekw)
        damo_export_ok = True
        print(f"  -> ONNX export OK ({damo_onnx.stat().st_size/1e6:.1f} MB)")
    except Exception as e:  # noqa: BLE001
        print(f"  -> ONNX export FAILED ({type(e).__name__}): {e}")
        traceback.print_exc()
        damo_verdict = (f"DAMO-YOLO TRT: REGRESSED -- export still fails WITH head.nms=False "
                        f"({type(e).__name__}: {str(e).splitlines()[0][:140]})")

    if damo_export_ok:
        _step("6b  TensorRT parse/build of the DAMO ONNX")
        try:
            import tensorrt as trt
            lg = trt.Logger(trt.Logger.WARNING)
            bld = trt.Builder(lg)
            ncf = trt.NetworkDefinitionCreationFlag
            flags = (1 << int(ncf.EXPLICIT_BATCH)) if hasattr(ncf, "EXPLICIT_BATCH") else 0
            net = bld.create_network(flags)
            prs = trt.OnnxParser(net, lg)
            if not prs.parse(damo_onnx.read_bytes()):
                errs = "; ".join(str(prs.get_error(i)) for i in range(prs.num_errors))
                raise RuntimeError(f"ONNX parse failed: {errs}")
            print(f"  -> parsed OK ({net.num_layers} layers)")
            if RUN_FULL_BUILD:
                cfg = bld.create_builder_config()
                try:
                    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
                except AttributeError:
                    cfg.max_workspace_size = 4 << 30
                f16 = getattr(trt.BuilderFlag, "FP16", None)
                if f16 is not None and getattr(bld, "platform_has_fast_fp16", True):
                    cfg.set_flag(f16)
                ser = bld.build_serialized_network(net, cfg)
                if ser is None:
                    raise RuntimeError("build_serialized_network returned None")
                print("  -> engine built OK")
                damo_verdict = ("DAMO-YOLO TRT: OK (fix validated) -- with head.nms=False, "
                                "export + parse + FP16 engine build all succeeded")
            else:
                damo_verdict = ("DAMO-YOLO TRT: ONNX export OK, parse OK; engine build SKIPPED "
                                "(set TRT_SMOKE_FULL_BUILD=1 to test the full FP16 build)")
        except Exception as e:  # noqa: BLE001
            print(f"  -> TRT parse/build FAILED ({type(e).__name__}): {e}")
            traceback.print_exc()
            damo_verdict = (f"DAMO-YOLO TRT: ONNX export OK, failed at engine build -- "
                            f"{type(e).__name__}: {str(e).splitlines()[0][:160]}")

    for stale in damo_onnx.parent.glob("_damo_smoke_export.onnx*"):
        try:
            stale.unlink()
        except OSError:
            pass

    _step("DAMO-YOLO TRT VERDICT")
    print("  " + damo_verdict)


def main() -> int:
    print("=" * 72)
    print(f"RUN TRT SMOKE — yolox_m boundary walk + DAMO diagnosis  "
          f"(RUN_FULL_BUILD={RUN_FULL_BUILD})")
    print("=" * 72)
    _yolox_walk()
    _damo_diagnosis()
    return 0


if __name__ == "__main__":
    sys.exit(main())
