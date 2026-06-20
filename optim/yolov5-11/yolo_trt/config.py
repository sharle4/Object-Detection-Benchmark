"""Shared configuration — protocol locked across all 6 models.

Identical measurement protocol to the FP32 study (warmup 50 / 1000 timed,
CUDA events, batch=1, seed 42, COCO val2017 2000-image subset) so that
TensorRT numbers are directly comparable with the profiling report.
"""
from pathlib import Path

# ---------------------------------------------------------------- protocol
IMG_SIZE     = 640
BATCH        = 1
SEED         = 42
WARMUP_ITERS = 50
TIMED_ITERS  = 1000

# ---------------------------------------------------------------- data
LATENCY_IMAGE    = "assets/000000000139.jpg"
COCO_VAL_IMAGES  = "datasets/coco/val2017"
COCO_VAL_ANN     = "datasets/coco/annotations/instances_val2017.json"
SUBSET_SIZE      = 2000
SUBSET_SEED      = 42
SUBSET_LIST_TXT  = "results/coco_subset_2000.txt"

# ---------------------------------------------------------------- artifacts
ONNX_DIR    = Path("artifacts/onnx")
ENGINE_DIR  = Path("artifacts/engines")
CACHE_DIR   = Path("artifacts/caches")     # timing caches + INT8 calib caches
RESULTS_DIR = Path("results")
for _d in (ONNX_DIR, ENGINE_DIR, CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- NMS (in-engine)
NMS_MAX_DET    = 300      # COCO protocol: 300 detections / image
NMS_CONF_THRES = 0.001    # mAP protocol threshold (use 0.25 for deployment)
NMS_IOU_THRES  = 0.65

# ---------------------------------------------------------------- TRT build
OPSET_PREFERRED   = 17     # auto-lowered if the installed exporter rejects it
WORKSPACE_GB      = 8      # T4 has 16 GB; leave headroom for buffers
BUILDER_OPT_LEVEL = 5      # max tactic search — pay once at build time
FP16_FALLBACK_PATTERNS = [
    # layers forced to FP32 if FP16 mAP drop exceeds MAP_TOLERANCE
    "EfficientNMS", "Sigmoid", "Softmax",
]
MAP_TOLERANCE = 0.003      # ≤ 0.3 % absolute mAP degradation allowed

# ---------------------------------------------------------------- models
# e2e=True  -> head already emits final (1, 300, 6) detections (NMS-free v10)
# nms_plugin=True -> splice EfficientNMS_TRT into the ONNX graph
MODELS = {
    "yolov5s":  dict(weights="yolov5su.pt", yaml=None,           e2e=False, nms_plugin=True),
    "yolov6s":  dict(weights=None,          yaml="yolov6s.yaml", e2e=False, nms_plugin=True),
    "yolov8s":  dict(weights="yolov8s.pt",  yaml=None,           e2e=False, nms_plugin=True),
    "yolov9s":  dict(weights="yolov9s.pt",  yaml=None,           e2e=False, nms_plugin=True),
    "yolov10s": dict(weights="yolov10s.pt", yaml=None,           e2e=True,  nms_plugin=False),
    "yolov11s": dict(weights="yolo11s.pt",  yaml=None,           e2e=False, nms_plugin=True),
}
MODEL_ORDER = list(MODELS)

VARIANTS = ["trt_fp16", "trt_fp16_graph", "trt_int8_graph"]
