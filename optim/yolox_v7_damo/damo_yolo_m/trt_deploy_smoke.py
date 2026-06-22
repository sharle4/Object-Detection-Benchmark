"""DAMO-YOLO-M — deploy-mode TensorRT export SMOKE TEST (S3+ diagnostic).

Why this script exists (separate from trt_deploy_export.py)
-----------------------------------------------------------
`trt_deploy_export.py` runs the FULL deploy-mode pipeline: set the head's deploy
flags, ONNX-export, build an FP16 engine, then run the 1000-iter protocol benchmark
and write all the CSV/JSON deliverables. That is expensive (engine auto-tuning is
minutes on a T4). This script is the cheap PRE-FLIGHT check that the deploy path
actually works on the *live vendored* DAMO-YOLO before committing to that full run.

The canonical TRT stage in `optimize.py` is *known* to fail for DAMO: the pristine
`ZeroHead.forward_eval` runs an in-forward torchvision NMS and returns a `BoxList`
(data-dependent shapes) that `torch.onnx.export` cannot trace. The fix is "deploy
mode" (`head.nms=False`, `head.export_with_post=False`) which bypasses that NMS and
returns the raw `(cls_scores, bbox_preds)` tensors — a static, exportable graph. But
the exact head attribute names were inferred from upstream `tools/converter.py`, not
verified against the vendored revision. This smoke test verifies them on the live
repo and walks the whole path in six explicitly-labelled steps, printing a PASS/FAIL
summary so any failure is visible at a glance.

Each step's outcome gates the next where a dependency exists (STEP 5 needs STEP 4's
ONNX; STEP 6 needs STEP 5's engine). Every step is wrapped so one failure prints its
full traceback and still lets the summary render.

Side effects: mutates only a freshly-loaded in-memory model and writes only throwaway
artifacts (a /tmp ONNX + the deploy engine cache that trt_deploy_export.py also uses).
It does NOT touch trt_deploy_export.py, optimize.py, load.py, bench.py,
shared/__init__.py, or any frozen file. TensorRTWrapper is imported DIRECTLY from
optim.yolox_v7_damo.shared.tensorrt_wrapper, exactly like every optimize.py.

Run from the repo root (Colab T4, after the standalone `tensorrt` + `onnx` install):
    python -m optim.yolox_v7_damo.damo_yolo_m.trt_deploy_smoke
"""
from __future__ import annotations

import inspect
import random
import traceback
from pathlib import Path

import numpy as np
import torch

# Frozen project infrastructure (dataset module is generated at runtime on Colab).
from models.yolo_x_v7_damo._yolo_coco_dataset import get_coco_val_subset_yolo
from models.yolo_x_v7_damo.damo_yolo_m.load import load_model
# Shared optimization brick — imported DIRECTLY (shared/__init__.py is frozen),
# exactly like every optimize.py and trt_deploy_export.py.
from optim.yolox_v7_damo.shared.tensorrt_wrapper import TensorRTWrapper

# DAMO-YOLO preprocessing: RGB kept in [0, 255], no mean/std — matches bench.py.
PREPROC = dict(channel_order="rgb", scale=1.0)

# Mirror trt_deploy_export.py exactly so STEP 5 reuses the same engine cache / freshness
# check ("call TensorRTWrapper exactly as trt_deploy_export.py does").
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOAD_PY = PROJECT_ROOT / "models" / "yolo_x_v7_damo" / "damo_yolo_m" / "load.py"
ENGINE_PATH = (PROJECT_ROOT / "results" / "yolox_v7_damo" / "optimized"
               / "damo_yolo_m" / "engine_deploy_fp16.trt")
ONNX_PATH = Path("/tmp/damo_deploy_smoke.onnx")

# Attribute-name keywords STEP 1 reports the ground truth for.
HEAD_KEYWORDS = ("nms", "deploy", "export", "end2end")


def _seed_all(seed: int = 42) -> None:
    """Protocol seeds — identical to every bench.py / optimize.py main()."""
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class _Steps:
    """Tiny ordered PASS/FAIL/SKIP tracker so the bottom summary is unambiguous."""

    def __init__(self):
        self.order = []          # preserves declaration order for the summary
        self.status = {}         # name -> "PASS" | "FAIL" | "SKIP"
        self.detail = {}         # name -> one-line explanation

    def record(self, name: str, ok: bool, detail: str = "") -> bool:
        self.order.append(name)
        self.status[name] = "PASS" if ok else "FAIL"
        self.detail[name] = detail
        return ok

    def skip(self, name: str, detail: str) -> None:
        self.order.append(name)
        self.status[name] = "SKIP"
        self.detail[name] = detail

    def print_summary(self) -> None:
        print("\n" + "=" * 72)
        print("SMOKE TEST SUMMARY")
        print("=" * 72)
        for name in self.order:
            print(f"  [{self.status[name]:<4}] {name}"
                  + (f"  — {self.detail[name]}" if self.detail[name] else ""))
        print("=" * 72)
        n_pass = sum(v == "PASS" for v in self.status.values())
        n_fail = sum(v == "FAIL" for v in self.status.values())
        n_skip = sum(v == "SKIP" for v in self.status.values())
        verdict = "ALL DEPLOY-PATH STEPS PASSED" if n_fail == 0 and n_skip == 0 else (
            "DEPLOY PATH BROKE — see the FAIL step above" if n_fail else
            "DEPLOY PATH HALTED EARLY — see the first non-PASS step")
        print(f"  {n_pass} passed, {n_fail} failed, {n_skip} skipped  →  {verdict}")
        print("=" * 72)


def _header(step: str) -> None:
    print("\n" + "-" * 72)
    print(step)
    print("-" * 72)


def _is_boxlist(obj) -> bool:
    """True if `obj` is (or contains) a DAMO `BoxList` — the non-exportable shape."""
    if type(obj).__name__ == "BoxList":
        return True
    if isinstance(obj, (list, tuple)):
        return any(type(o).__name__ == "BoxList" for o in obj)
    return False


def main() -> None:
    _seed_all(42)
    steps = _Steps()
    cuda = torch.cuda.is_available()
    print(f"device: {'cuda:' + torch.cuda.get_device_name(0) if cuda else 'cpu'}")

    # ===== STEP 1 — Head attribute inspection (ground truth on live vendored repo) =====
    _header("STEP 1 — Head attribute inspection")
    model = None
    try:
        model = load_model()
        head = getattr(model, "head", None)
        if head is None:
            steps.record("STEP 1 head inspection", False, "model has no .head attribute")
        else:
            print(f"type(model.head) = {type(head)}")
            matches = []
            for name in sorted(dir(head)):
                if not any(k in name.lower() for k in HEAD_KEYWORDS):
                    continue
                try:
                    val = getattr(head, name)
                except Exception as e:  # noqa: BLE001
                    val = f"<unreadable: {e!r}>"
                if inspect.isroutine(val):
                    continue  # skip methods/functions; we want the flag attributes
                matches.append(name)
                print(f"  head.{name} = {val!r}")
            if not matches:
                print(f"  (no attribute name contains any of {HEAD_KEYWORDS})")
            steps.record("STEP 1 head inspection", True,
                         f"{type(head).__name__}, {len(matches)} matching attrs")
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        steps.record("STEP 1 head inspection", False, "load_model()/inspection raised")

    # ===== STEP 2 — Set deploy flags and verify they were accepted =====================
    _header("STEP 2 — Set deploy flags (head.nms=False, head.export_with_post=False)")
    if model is None or getattr(model, "head", None) is None:
        steps.skip("STEP 2 set deploy flags", "no model/head from STEP 1")
    else:
        try:
            head = model.head
            head.nms = False
            head.export_with_post = False
            # Read them back — assert the live object actually accepted both writes.
            assert head.nms is False, f"head.nms read back as {head.nms!r}"
            assert head.export_with_post is False, \
                f"head.export_with_post read back as {head.export_with_post!r}"
            print("  set head.nms = False                 (verified)")
            print("  set head.export_with_post = False    (verified)")
            steps.record("STEP 2 set deploy flags", True, "both flags read back False")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            steps.record("STEP 2 set deploy flags", False, "set/verify raised")

    # ===== STEP 3 — Dry-run forward pass (confirm output is no longer a BoxList) =======
    _header("STEP 3 — Dry-run forward pass")
    x = None
    if model is None:
        steps.skip("STEP 3 dry-run forward", "no model from STEP 1")
    else:
        try:
            device = next(model.parameters()).device
            ds = get_coco_val_subset_yolo(n_images=2000, img_size=640, **PREPROC)
            x = ds[0][0].unsqueeze(0).to(device)
            model.eval()
            with torch.no_grad():
                out = model(x)
            print(f"  type(output) = {type(out)}")
            if isinstance(out, (tuple, list)):
                print(f"  element types  = {[type(t).__name__ for t in out]}")
                print(f"  element shapes = {[tuple(t.shape) for t in out if hasattr(t, 'shape')]}")
            elif hasattr(out, "shape"):
                print(f"  output shape   = {tuple(out.shape)}")
            if _is_boxlist(out):
                steps.record("STEP 3 dry-run forward", False,
                             "output is STILL a BoxList — deploy flags did not bypass NMS")
            else:
                steps.record("STEP 3 dry-run forward", True,
                             f"output is {type(out).__name__} (no BoxList)")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            steps.record("STEP 3 dry-run forward", False, "forward raised")

    # ===== STEP 4 — ONNX export attempt ===============================================
    _header(f"STEP 4 — ONNX export attempt (opset 17 → {ONNX_PATH})")
    onnx_ok = False
    if model is None or x is None:
        steps.skip("STEP 4 ONNX export", "no model/input from earlier steps")
    else:
        try:
            ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)
            model.eval()
            with torch.no_grad():
                torch.onnx.export(
                    model, x, str(ONNX_PATH),
                    opset_version=17,
                    input_names=["images"],
                    do_constant_folding=True,
                    dynamo=False,  # legacy tracer — robust path for these graphs
                )
            size_mb = ONNX_PATH.stat().st_size / 1e6
            print(f"  ONNX export OK — {size_mb:.2f} MB at {ONNX_PATH}")
            try:
                import onnx  # noqa: PLC0415 — only needed to read node names
                graph = onnx.load(str(ONNX_PATH)).graph
                names = [o.name for o in graph.output[:5]]
                print(f"  first {len(names)} output node names: {names}")
            except Exception as e:  # noqa: BLE001 — onnx introspection is best-effort
                print(f"  (could not read output node names: {e!r})")
            onnx_ok = True
            steps.record("STEP 4 ONNX export", True, f"{size_mb:.2f} MB written")
        except Exception:  # noqa: BLE001
            print("  ONNX export FAILED — full traceback:")
            traceback.print_exc()
            steps.record("STEP 4 ONNX export", False,
                         "torch.onnx.export raised (likely in-forward NMS/decode)")

    # ===== STEP 5 — TRT engine build attempt (only if STEP 4 passed) ==================
    _header("STEP 5 — TensorRT FP16 engine build attempt")
    trt_model = None
    if not onnx_ok:
        steps.skip("STEP 5 TRT engine build", "STEP 4 (ONNX export) did not pass")
    else:
        try:
            ENGINE_PATH.parent.mkdir(parents=True, exist_ok=True)
            # Exactly as trt_deploy_export.py builds it: deploy-mode model, FP16,
            # same engine cache path + load.py freshness check.
            trt_model = TensorRTWrapper(
                model, x, precision="fp16",
                engine_cache_path=ENGINE_PATH, invalidate_if_newer_than=LOAD_PY,
            )
            cache_hit = trt_model.engine_cache_hit
            build_s = trt_model.engine_build_time_s
            print(f"  engine backend    : {trt_model.backend}")
            print(f"  engine cache hit  : {cache_hit}")
            print(f"  build time        : {build_s:.1f} s" + (" (cached)" if cache_hit else ""))
            steps.record("STEP 5 TRT engine build", True,
                         f"{trt_model.backend}, cache_hit={cache_hit}, {build_s:.1f}s")
        except Exception:  # noqa: BLE001
            print("  TRT engine build FAILED — full traceback:")
            traceback.print_exc()
            steps.record("STEP 5 TRT engine build", False, "TensorRTWrapper raised")

    # ===== STEP 6 — Single inference through the engine (only if STEP 5 passed) ========
    _header("STEP 6 — Single inference through the TRT engine")
    if trt_model is None:
        steps.skip("STEP 6 TRT inference", "STEP 5 (engine build) did not pass")
    else:
        try:
            with torch.no_grad():
                out = trt_model(x)
            if isinstance(out, (tuple, list)):
                print(f"  engine output types  = {[type(t).__name__ for t in out]}")
                print(f"  engine output shapes = {[tuple(t.shape) for t in out if hasattr(t, 'shape')]}")
            elif hasattr(out, "shape"):
                print(f"  engine output shape  = {tuple(out.shape)}")
            else:
                print(f"  engine output type   = {type(out).__name__}")
            steps.record("STEP 6 TRT inference", True, "engine ran end-to-end")
        except Exception:  # noqa: BLE001
            print("  TRT inference FAILED — full traceback:")
            traceback.print_exc()
            steps.record("STEP 6 TRT inference", False, "engine forward raised")

    steps.print_summary()


if __name__ == "__main__":
    main()
