"""Baseline benchmark for DN-DETR R50. Mandatory protocol; see models.detr._bench_common.run_bench.

DN-DETR's load_model() returns an HF-shaped wrapper (see dn_detr_r50/load.py::_DnDetrHFShim),
so it shares the exact code path of the four HF DETR models.
"""
from models.detr._bench_common import run_bench
from models.detr.dn_detr_r50.load import load_model

MODEL_NAME = "dn_detr_r50"

if __name__ == "__main__":
    run_bench(MODEL_NAME, load_model)
