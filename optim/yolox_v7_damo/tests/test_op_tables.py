"""Fixture unit tests for the per-op table machinery — pure Python, NO torch / NO GPU.

These prove the join / labeling / table-building logic in stage_profiler.py is correct
WITHOUT inventing any model number: every input is a hand-written synthetic stage_ops
CSV, every assertion checks the deterministic transform. Run from the repo root:

    python optim/yolox_v7_damo/tests/test_op_tables.py

Covers: FIX A (opaque-stage sentinel), FIX B (Conv_total headline joins TRT), FIX C
(BatchNorm fused_into_conv vs opaque precedence), FIX D (no silent blanks), the
sequential table's vs-previous factors, the cross-model stacked table, and that
stage_names.MODEL_STAGE_NAMES stays in sync with each optimize.py's STAGE_NAMES literal.
"""
from __future__ import annotations

import ast
import csv
import importlib.util
import tempfile
from pathlib import Path

_HERE = Path(__file__).resolve().parent           # optim/yolo/tests
_YOLO = _HERE.parent                               # optim/yolo
_SHARED = _YOLO / "shared"


def _load(mod_name, path):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sp = _load("_sp_test", _SHARED / "stage_profiler.py")
names = _load("_names_test", _SHARED / "stage_names.py")

SENTINELS = {sp.SENT_FUSED_INTO_CONV, sp.SENT_OPAQUE, sp.SENT_TRT_NOT_SEP,
             sp.SENT_BELOW_THRESHOLD, sp.SENT_STAGE_NOT_RUN, sp.SENT_NOT_IN_PIPELINE}


# --------------------------------------------------------------------------- helpers
def _write_stage(stage_dir, stage, op_to_ms):
    """Write a synthetic stage_ops/<stage>_ops.csv from {op: mean_ms}."""
    d = Path(stage_dir) / "stage_ops"
    d.mkdir(parents=True, exist_ok=True)
    total = sum(op_to_ms.values()) or 1.0
    with open(d / f"{stage}_ops.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op_type", "mean_ms", "pct_of_total"])
        for op, ms in op_to_ms.items():
            w.writerow([op, ms, round(ms / total * 100, 3)])


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _by_op(rows):
    return {r["op_type"]: r for r in rows}


def _is_number(s):
    try:
        float(s)
        return True
    except (TypeError, ValueError):
        return False


def _assert_no_blanks(rows, label):
    """FIX D: every cell is a number or a known sentinel — never '' / None."""
    for r in rows:
        for k, v in r.items():
            assert v is not None and v != "", f"{label}: blank cell {k!r} in row {r['op_type']!r}"
            if k in ("op_type", "model"):
                continue
            assert _is_number(v) or v in SENTINELS, \
                f"{label}: cell {k}={v!r} (op {r['op_type']!r}) is neither number nor sentinel"


def _approx(s, expected, tol=1e-3):
    return _is_number(s) and abs(float(s) - expected) <= tol


# --------------------------------------------------------------------------- fixtures
# A yolox_m-shaped model: baseline + conv_bn (BN folded away) + amp (per-op) +
# cuda_graphs & torch_compile (opaque fused graphs) + tensorrt (coarse buckets).
YOLOX_STAGES = ["baseline", "conv_bn_fusion", "amp_fp16", "cuda_graphs",
                "torch_compile", "tensorrt_fp16"]


def _make_yolox(stage_dir):
    _write_stage(stage_dir, "baseline",
                 {"Conv3x3": 8.0, "Conv1x1": 3.0, "BatchNorm2d": 2.0, "SiLU": 1.5, "MaxPool2d": 0.5})
    _write_stage(stage_dir, "conv_bn_fusion",      # BN folded -> absent
                 {"Conv3x3": 8.1, "Conv1x1": 3.0, "SiLU": 1.5, "MaxPool2d": 0.5})
    _write_stage(stage_dir, "amp_fp16",            # faster, still per-op
                 {"Conv3x3": 4.0, "Conv1x1": 1.5, "SiLU": 1.0, "MaxPool2d": 0.4})
    _write_stage(stage_dir, "cuda_graphs", {sp.FUSED_PLACEHOLDER: 15.0})
    _write_stage(stage_dir, "torch_compile", {sp.FUSED_PLACEHOLDER: 14.0})
    # TRT coarse buckets: Conv3x3 collapsed to generic "Conv"; Conv1x1 survives by name.
    _write_stage(stage_dir, "tensorrt_fp16",
                 {"Conv": 2.5, "Conv1x1": 0.8, "SiLU": 0.5, "MaxPool2d": 0.3,
                  "other_trt_layer": 0.4})


# ----------------------------------------------------------------------------- tests
def test_speedup_factors_and_sequential():
    with tempfile.TemporaryDirectory() as tmp:
        md = Path(tmp) / "yolox_m"
        _make_yolox(md)
        sp.compute_speedup_factors("yolox_m", YOLOX_STAGES, md)
        sp.build_sequential_latency_table("yolox_m", YOLOX_STAGES, md)

        fac = _by_op(_read_rows(md / "op_speedup_factors.csv"))
        seq_rows = _read_rows(md / "op_latency_sequential.csv")
        seq = _by_op(seq_rows)
        _assert_no_blanks(list(fac.values()), "op_speedup_factors")
        _assert_no_blanks(seq_rows, "op_latency_sequential")

        # FIX B: Conv_total is the headline (first) row and joins end-to-end incl. TRT.
        assert seq_rows[0]["op_type"] == sp.CONV_TOTAL, "Conv_total must be the headline row"
        assert _approx(fac[sp.CONV_TOTAL]["baseline_ms"], 11.0), "Conv_total base = 8.0+3.0"
        assert _approx(fac[sp.CONV_TOTAL]["tensorrt_fp16_ms"], 3.3), "TRT Conv_total = 2.5+0.8"
        assert _approx(fac[sp.CONV_TOTAL]["tensorrt_fp16_factor"], 11.0 / 3.3)

        # CAUSE 3 / FIX B: Conv3x3 cannot be isolated in TRT (collapsed to 'Conv'),
        # but Conv1x1 survives by name -> only Conv_total rescues the conv comparison.
        assert fac["Conv3x3"]["tensorrt_fp16_factor"] == sp.SENT_TRT_NOT_SEP
        assert _approx(fac["Conv1x1"]["tensorrt_fp16_ms"], 0.8)

        # FIX A: the two fused/compiled stages are opaque for EVERY op.
        for op in ("Conv3x3", "Conv1x1", "SiLU"):
            assert fac[op]["cuda_graphs_factor"] == sp.SENT_OPAQUE
            assert fac[op]["torch_compile_factor"] == sp.SENT_OPAQUE

        # FIX C: BN folded by conv_bn_fusion -> fused_into_conv in the per-op stages
        # at/after it; opaque where the stage itself is a fused graph; TRT-fused at TRT.
        assert fac["BatchNorm2d"]["conv_bn_fusion_factor"] == sp.SENT_FUSED_INTO_CONV
        assert fac["BatchNorm2d"]["amp_fp16_factor"] == sp.SENT_FUSED_INTO_CONV
        assert fac["BatchNorm2d"]["cuda_graphs_factor"] == sp.SENT_OPAQUE
        assert fac["BatchNorm2d"]["tensorrt_fp16_factor"] == sp.SENT_TRT_NOT_SEP

        # Sequential vs-previous factor: amp Conv3x3 vs the conv_bn_fusion stage (8.1/4.0).
        assert _approx(seq["Conv3x3"]["amp_fp16_factor_vs_previous_stage"], 8.1 / 4.0)
        assert _approx(seq["Conv3x3"]["amp_fp16_factor_vs_baseline"], 8.0 / 4.0)

        # Meta granularity per stage.
        meta = {r["stage"]: r["profiling_granularity"]
                for r in _read_rows(md / "op_speedup_factors_meta.csv")}
        assert meta["baseline"] == sp.GRAN_PER_OP
        assert meta["conv_bn_fusion"] == sp.GRAN_PER_OP
        assert meta["cuda_graphs"] == sp.GRAN_FUSED
        assert meta["torch_compile"] == sp.GRAN_FUSED
        assert meta["tensorrt_fp16"] == sp.GRAN_TRT_COARSE
    print("  ok  test_speedup_factors_and_sequential")


def test_damo_compile_first_is_opaque():
    """CAUSE 4: torch.compile FIRST -> conv_bn & amp profile a compiled graph -> opaque
    wins over fused_into_conv for BN (the whole stage is unprofilable per-op)."""
    stages = ["baseline", "torch_compile", "conv_bn_fusion", "amp_fp16", "tensorrt_fp16"]
    with tempfile.TemporaryDirectory() as tmp:
        md = Path(tmp) / "damo_yolo_m"
        _write_stage(md, "baseline",
                     {"Conv3x3": 6.0, "Conv1x1": 4.0, "BatchNorm2d": 3.0, "SiLU": 2.0})
        _write_stage(md, "torch_compile", {sp.FUSED_PLACEHOLDER: 18.0})
        _write_stage(md, "conv_bn_fusion", {sp.FUSED_PLACEHOLDER: 17.0})
        _write_stage(md, "amp_fp16", {sp.FUSED_PLACEHOLDER: 12.0})
        _write_stage(md, "tensorrt_fp16", {sp.TRT_PLACEHOLDER: 9.0})  # lone TRT placeholder

        sp.compute_speedup_factors("damo_yolo_m", stages, md)
        fac = _by_op(_read_rows(md / "op_speedup_factors.csv"))
        _assert_no_blanks(list(fac.values()), "damo op_speedup_factors")
        # conv_bn stage is opaque -> opaque sentinel (NOT fused_into_conv) for BN.
        assert fac["BatchNorm2d"]["conv_bn_fusion_factor"] == sp.SENT_OPAQUE
        assert fac["Conv3x3"]["amp_fp16_factor"] == sp.SENT_OPAQUE
        # lone TRT placeholder -> trt_fused_not_separable for every op incl. Conv_total.
        assert fac[sp.CONV_TOTAL]["tensorrt_fp16_factor"] == sp.SENT_TRT_NOT_SEP
        meta = {r["stage"]: r["profiling_granularity"]
                for r in _read_rows(md / "op_speedup_factors_meta.csv")}
        assert meta["torch_compile"] == sp.GRAN_FUSED
        assert meta["tensorrt_fp16"] == sp.GRAN_TRT_FUSED
    print("  ok  test_damo_compile_first_is_opaque")


def test_missing_stage_is_stage_not_run():
    stages = ["baseline", "amp_fp16", "torch_compile", "tensorrt_fp16"]
    with tempfile.TemporaryDirectory() as tmp:
        md = Path(tmp) / "yolov7"
        _write_stage(md, "baseline", {"Conv3x3": 5.0, "SiLU": 1.0})
        # amp_fp16 / torch_compile / tensorrt_fp16 CSVs intentionally absent.
        sp.compute_speedup_factors("yolov7", stages, md)
        fac = _by_op(_read_rows(md / "op_speedup_factors.csv"))
        _assert_no_blanks(list(fac.values()), "yolov7 op_speedup_factors")
        assert fac["Conv3x3"]["amp_fp16_factor"] == sp.SENT_STAGE_NOT_RUN
        assert fac["Conv3x3"]["tensorrt_fp16_factor"] == sp.SENT_STAGE_NOT_RUN
    print("  ok  test_missing_stage_is_stage_not_run")


def test_cross_model_table():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_yolox(root / "yolox_m")
        # a flat model with no conv_bn / cuda_graphs stages
        _write_stage(root / "yolov7", "baseline", {"Conv3x3": 5.0, "SiLU": 1.0})
        _write_stage(root / "yolov7", "amp_fp16", {"Conv3x3": 2.5, "SiLU": 0.6})
        _write_stage(root / "yolov7", "torch_compile", {sp.FUSED_PLACEHOLDER: 6.0})
        _write_stage(root / "yolov7", "tensorrt_fp16", {"Conv": 1.5, "SiLU": 0.4})
        msn = {"yolox_m": YOLOX_STAGES,
               "yolov7": ["baseline", "amp_fp16", "torch_compile", "tensorrt_fp16"]}
        out = root / "op_latency_sequential_ALL.csv"
        sp.build_cross_model_sequential_table(msn, root, out, names.CANONICAL_STAGES)
        rows = _read_rows(out)
        _assert_no_blanks(rows, "cross_model")
        assert {r["model"] for r in rows} == {"yolox_m", "yolov7"}
        # yolov7 never runs conv_bn_fusion / cuda_graphs -> stage_not_in_pipeline.
        v7 = [r for r in rows if r["model"] == "yolov7"]
        for r in v7:
            assert r["conv_bn_fusion_ms"] == sp.SENT_NOT_IN_PIPELINE
            assert r["cuda_graphs_factor_vs_baseline"] == sp.SENT_NOT_IN_PIPELINE
        # yolox_m DOES run them -> not the not-in-pipeline sentinel.
        ym = [r for r in rows if r["model"] == "yolox_m"]
        assert all(r["cuda_graphs_ms"] != sp.SENT_NOT_IN_PIPELINE for r in ym)
    print("  ok  test_cross_model_table")


def test_stage_names_in_sync_with_optimize_py():
    """ast-parse each optimize.py's STAGE_NAMES literal (no torch import executed) and
    assert it equals stage_names.MODEL_STAGE_NAMES — guards against drift."""
    for model, expected in names.MODEL_STAGE_NAMES.items():
        src = (_YOLO / model / "optimize.py").read_text()
        tree = ast.parse(src)
        found = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "STAGE_NAMES":
                        found = ast.literal_eval(node.value)
        assert found is not None, f"{model}: STAGE_NAMES literal not found"
        assert found == expected, f"{model}: optimize.py {found} != stage_names {expected}"
    print("  ok  test_stage_names_in_sync_with_optimize_py")


if __name__ == "__main__":
    test_speedup_factors_and_sequential()
    test_damo_compile_first_is_opaque()
    test_missing_stage_is_stage_not_run()
    test_cross_model_table()
    test_stage_names_in_sync_with_optimize_py()
    print("ALL TESTS PASSED")
