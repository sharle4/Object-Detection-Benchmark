"""Baseline benchmark for Deformable DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench."""
from models.detr._bench_common import run_bench
from models.detr.deformable_detr_r50.load import load_model

MODEL_NAME = "deformable_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
