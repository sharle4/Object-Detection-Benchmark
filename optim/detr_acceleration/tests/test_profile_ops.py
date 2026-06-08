"""Unit tests for profile_ops' pure (torch-free) helpers.

profile_ops imports torch lazily, so aggregate_optypes / diff_ops /
rank_leaderboard / write_op_csv need no GPU. The profiler path is Colab-verified.

    python -m pytest optim/detr_acceleration/tests/test_profile_ops.py -v
"""
import csv  # noqa: F401  (used by later write_op_csv tests)

from optim.detr_acceleration.profile_ops import OP_COLUMNS, aggregate_optypes, diff_ops, rank_leaderboard, write_op_csv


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


def _row(model, config, op, speedup, delta):
    return {
        "model": model, "config": config, "op_type": op,
        "baseline_ms": 0.0, "config_ms": 0.0, "delta_ms": delta,
        "speedup": speedup, "fused": op == "fused/other", "notes": "",
    }


def test_leaderboard_ranks_by_speedup_desc_within_config():
    rows = [
        _row("detr_r50", "+amp", "ReLU", 1.111, 0.2),
        _row("detr_r50", "+amp", "Conv2d", 1.667, 6.0),
    ]
    md = rank_leaderboard(rows)
    assert "## +amp" in md
    assert md.index("Conv2d") < md.index("ReLU")  # higher speedup ranked first


def test_leaderboard_handles_folded_and_groups_configs():
    rows = [
        _row("detr_r50", "+amp", "Conv2d", 1.667, 6.0),
        _row("detr_r50", "+convbn", "FrozenBatchNorm2d", "folded", 13.0),
    ]
    md = rank_leaderboard(rows)
    assert "## +amp" in md
    assert "## +convbn" in md
    assert "folded" in md


def test_write_op_csv_roundtrip(tmp_path):
    rows = diff_ops(
        "detr_r50", "+amp",
        {"Conv2d": 15.0, "fused/other": 1.0},
        {"Conv2d": 9.0, "fused/other": 1.0},
    )
    p = tmp_path / "op_deltas.csv"
    write_op_csv(rows, p)
    with p.open(encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert list(got[0].keys()) == OP_COLUMNS
    assert got[0]["model"] == "detr_r50"
    assert got[0]["op_type"] == "Conv2d"


def test_leaderboard_tolerates_failure_rows_with_blank_delta():
    rows = [
        _row("detr_r50", "+amp", "Conv2d", 1.667, 6.0),
        {  # failure row as written by run() when a config fails to profile
            "model": "dab_detr_r50", "config": "+amp", "op_type": "fused/other",
            "baseline_ms": "", "config_ms": "", "delta_ms": "", "speedup": "",
            "fused": True, "notes": "FAILED: RuntimeError: boom",
        },
    ]
    md = rank_leaderboard(rows)  # must not raise
    assert "## +amp" in md
    assert "dab_detr_r50" in md
