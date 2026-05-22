"""
P2 — YOLO family benchmarking + PTQ INT8.

Submodules:
    models_setup     — YOLO config table, weights loading, precision casting
    dataset          — input tensor builders, COCO calibration subset helpers
    profiler_utils   — CUDA-event timing, percentile stats, memory tracking
    benchmark        — full sweep: eager / torch.compile / TensorRT, FP32/FP16/INT8
    visualize        — latency bars, distribution histograms, speedup plots
"""
