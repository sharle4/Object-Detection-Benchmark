"""Unit tests for the matrix runner's pure (torch-free) helpers.

These run anywhere - run_matrix imports torch lazily, so make_row / write_csv /
build_summary need no GPU. The benchmarking path itself is exercised on Colab.

    python -m pytest optim/detr_acceleration/tests/test_run_matrix.py -v
"""
import csv

from optim.detr_acceleration.run_matrix import (
    COLUMNS,
    build_summary,
    make_row,
    write_csv,
)

_LAT = {"p50": 77.481, "p95": 79.191, "fps": 12.901, "mean_ms": 77.55}


def test_make_row_with_latency_rounds_and_fills():
    r = make_row("detr_r50", "+convbn", precision="fp32",
                 optimization="conv+frozenbn fold", lat=_LAT, notes="folded 53")
    assert r["model"] == "detr_r50"
    assert r["config"] == "+convbn"
    assert r["backend"] == "eager"
    assert r["latency_p50_ms"] == 77.481
    assert r["latency_p95_ms"] == 79.191
    assert r["fps"] == 12.9
    assert r["notes"] == "folded 53"
    assert set(r) == set(COLUMNS)


def test_make_row_without_latency_is_blank():
    r = make_row("dab_detr_r50", "+amp", precision="?", optimization="+amp",
                 lat=None, notes="FAILED: RuntimeError")
    assert r["latency_p50_ms"] == ""
    assert r["latency_p95_ms"] == ""
    assert r["fps"] == ""
    assert "FAILED" in r["notes"]


def test_write_csv_roundtrip(tmp_path):
    rows = [
        make_row("detr_r50", "baseline", precision="fp32", optimization="none", lat=_LAT),
        make_row("detr_r50", "+amp", precision="fp16-autocast", optimization="amp", lat=None,
                 notes="FAILED: x"),
    ]
    p = tmp_path / "m.csv"
    write_csv(rows, p)
    with p.open(encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert list(got[0].keys()) == COLUMNS
    assert got[0]["model"] == "detr_r50"
    assert got[1]["latency_p50_ms"] == ""  # blank preserved


def test_build_summary_reports_speedup_and_best():
    rows = [
        make_row("detr_r50", "baseline", precision="fp32", optimization="none",
                 lat={"p50": 100.0, "p95": 110.0, "fps": 10.0}),
        make_row("detr_r50", "+convbn", precision="fp32", optimization="conv+frozenbn fold",
                 lat={"p50": 92.0, "p95": 95.0, "fps": 10.9}),
        make_row("detr_r50", "+amp", precision="fp16-autocast", optimization="amp autocast",
                 lat={"p50": 69.0, "p95": 89.0, "fps": 14.5}),
    ]
    md = build_summary(rows)
    assert "## detr_r50" in md
    assert "1.449x" in md or "1.449" in md  # 100/69
    assert "Best: `+amp`" in md


def test_build_summary_flags_failed_config():
    rows = [
        make_row("dab_detr_r50", "baseline", precision="fp32", optimization="none",
                 lat={"p50": 90.0, "p95": 95.0, "fps": 11.1}),
        make_row("dab_detr_r50", "+amp", precision="?", optimization="+amp",
                 lat=None, notes="FAILED: static half() unsupported"),
    ]
    md = build_summary(rows)
    assert "FAILED" in md
