"""Unit tests for profile_ops' pure (torch-free) helpers.

profile_ops imports torch lazily, so aggregate_optypes / diff_ops /
rank_leaderboard / write_op_csv need no GPU. The profiler path is Colab-verified.

    python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v
"""
import csv  # noqa: F401  (used by later write_op_csv tests)

from optim.detr_acceleration.profile_ops import OP_COLUMNS, aggregate_optypes, diff_ops


def test_aggregate_sums_per_optype_and_residual():
    records = [
        ("optype::Conv2d", 10.0),
        ("optype::Conv2d", 5.0),
        ("optype::ReLU", 2.0),
        ("some_aten_region", 99.0),  # not an optype:: tag -> ignored
    ]
    agg = aggregate_optypes(records, total_device_ms=20.0)
    assert agg["Conv2d"] == 15.0
    assert agg["ReLU"] == 2.0
    assert agg["fused/other"] == 3.0  # 20 - (15 + 2)


def test_aggregate_residual_floored_at_zero():
    agg = aggregate_optypes([("optype::Conv2d", 10.0)], total_device_ms=8.0)
    assert agg["fused/other"] == 0.0


def test_diff_computes_speedup_and_delta():
    rows = diff_ops(
        "detr_r50", "+amp",
        {"Conv2d": 15.0, "ReLU": 2.0, "fused/other": 1.0},
        {"Conv2d": 9.0, "ReLU": 2.0, "fused/other": 1.0},
    )
    by = {r["op_type"]: r for r in rows}
    assert by["Conv2d"]["speedup"] == 1.667
    assert by["Conv2d"]["delta_ms"] == 6.0
    assert by["ReLU"]["speedup"] == 1.0
    assert set(rows[0]) == set(OP_COLUMNS)


def test_diff_marks_folded_op():
    rows = diff_ops(
        "detr_r50", "+convbn",
        {"FrozenBatchNorm2d": 13.0, "Conv2d": 30.0},
        {"Conv2d": 30.0},  # FrozenBN gone after the fold
    )
    by = {r["op_type"]: r for r in rows}
    assert by["FrozenBatchNorm2d"]["speedup"] == "folded"
    assert by["FrozenBatchNorm2d"]["config_ms"] == 0.0


def test_diff_flags_fused_row():
    rows = diff_ops("detr_r50", "+amp", {"fused/other": 1.0}, {"fused/other": 1.0})
    assert rows[0]["fused"] is True
