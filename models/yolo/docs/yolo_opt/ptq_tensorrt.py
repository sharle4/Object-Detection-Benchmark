"""
ptq_tensorrt.py — PTQ INT8 via TensorRT.

Pipeline:
  1. Export the YOLO model to ONNX (Ultralytics has a built-in exporter).
  2. Build a TRT engine with INT8 precision and an EntropyCalibrator2.
     EntropyCalibrator2 is the KL-divergence minimisation calibrator from
     Migacz 2017 "8-bit Inference with TensorRT" — same idea as PyTorch's
     HistogramObserver, just implemented at engine-build time.
  3. Save the .engine file + a manifest of which layers got fused / ran in INT8.

Differences vs torch.ao PTQ (relevant for the recap table):
  * TRT fuses Conv + BN + activation (SiLU/ReLU/Mish) into a single CUDA kernel.
  * TRT can keep mixed precision (FP16 fallback for layers where INT8 would
    blow the per-tensor dynamic range — e.g. the DFL softmax).
  * Tensor Core paths: DP4A (sm_61), IMMA (sm_75+), HMMA (sm_70+ FP16).
"""
from __future__ import annotations
import argparse, os
from pathlib import Path
import numpy as np
import torch

from models import load, MODEL_ZOO

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit  # noqa: F401
    TRT_OK = True
except ImportError:
    TRT_OK = False

CALIB_CACHE = "calib.cache"


# --------------------------------------------------------------------------- #
# ONNX export                                                                 #
# --------------------------------------------------------------------------- #

def export_onnx(cfg: str, out_dir: Path, size: int = 640, opset: int = 17) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{cfg}.onnx"
    if onnx_path.exists():
        return onnx_path
    yolo, _ = load(cfg, device="cpu")
    # Ultralytics' exporter handles the Detect head's anchor/stride wiring.
    yolo.export(format="onnx", imgsz=size, opset=opset, simplify=True, dynamic=False)
    # Exporter writes next to the .pt weight; move it.
    src = Path(yolo.ckpt_path).with_suffix(".onnx")
    src.replace(onnx_path)
    return onnx_path


# --------------------------------------------------------------------------- #
# INT8 entropy calibrator                                                     #
# --------------------------------------------------------------------------- #

class CocoCalibrator(trt.IInt8EntropyCalibrator2 if TRT_OK else object):
    """Feeds batches of preprocessed images to TRT during engine build.
    Replace `_load_image_paths` with the real COCO val2017 listing."""

    def __init__(self, img_paths: list[str], batch: int = 8, size: int = 640):
        super().__init__()
        self.paths   = img_paths
        self.batch   = batch
        self.size    = size
        self.idx     = 0
        self.host    = np.zeros((batch, 3, size, size), dtype=np.float32)
        self.device  = cuda.mem_alloc(self.host.nbytes)

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.idx + self.batch > len(self.paths):
            return None
        for i, p in enumerate(self.paths[self.idx:self.idx+self.batch]):
            self.host[i] = self._preprocess(p)
        cuda.memcpy_htod(self.device, self.host)
        self.idx += self.batch
        return [int(self.device)]

    def read_calibration_cache(self):
        if os.path.exists(CALIB_CACHE):
            return open(CALIB_CACHE, "rb").read()

    def write_calibration_cache(self, cache):
        with open(CALIB_CACHE, "wb") as f:
            f.write(cache)

    def _preprocess(self, path: str) -> np.ndarray:
        # Letterbox to (size, size), BGR->RGB, /255, CHW. Match Ultralytics' preproc.
        import cv2
        img = cv2.imread(path)
        h, w = img.shape[:2]
        s = self.size / max(h, w)
        nh, nw = int(round(h*s)), int(round(w*s))
        img = cv2.resize(img, (nw, nh))
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        top  = (self.size - nh) // 2
        left = (self.size - nw) // 2
        canvas[top:top+nh, left:left+nw] = img
        canvas = canvas[:, :, ::-1].astype(np.float32) / 255.0   # BGR->RGB, normalize
        return canvas.transpose(2, 0, 1)                          # HWC->CHW


# --------------------------------------------------------------------------- #
# Engine build                                                                #
# --------------------------------------------------------------------------- #

def build_engine(onnx_path: Path, engine_path: Path,
                 calib: CocoCalibrator | None, fp16_fallback: bool = True,
                 workspace_gb: int = 4) -> None:
    assert TRT_OK, "tensorrt + pycuda not installed"
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(parser.get_error(i))
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1<<30))
    if calib is not None:
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calib
    if fp16_fallback:
        config.set_flag(trt.BuilderFlag.FP16)   # let TRT fall back per-layer

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TRT engine build returned None")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"  -> {engine_path}")


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #

def find_calib_images(coco_val_dir: str | None, n: int = 500) -> list[str]:
    if not coco_val_dir or not Path(coco_val_dir).exists():
        return []
    return sorted([str(p) for p in Path(coco_val_dir).glob("*.jpg")])[:n]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfgs",   nargs="+", default=list(MODEL_ZOO))
    ap.add_argument("--coco",   default=os.environ.get("COCO_VAL", ""),
                    help="path to coco/val2017 (used for calibration)")
    ap.add_argument("--size",   type=int, default=640)
    ap.add_argument("--batch",  type=int, default=8)
    ap.add_argument("--out",    default="results/int8_trt")
    args = ap.parse_args()

    out = Path(args.out)
    for cfg in args.cfgs:
        print(f"\n=== TRT-INT8 {cfg} ===")
        onnx = export_onnx(cfg, out, size=args.size)
        imgs = find_calib_images(args.coco)
        if not imgs:
            print("  [warn] no COCO calibration images — building FP16-only engine")
            calib = None
        else:
            calib = CocoCalibrator(imgs, batch=args.batch, size=args.size)
        build_engine(onnx, out / f"{cfg}_int8.engine", calib)
