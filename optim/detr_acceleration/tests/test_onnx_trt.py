"""Torch-free unit tests for onnx_trt pure helpers (local bar)."""
from optim.detr_acceleration.onnx_trt import (
    build_trtexec_cmd,
    parse_trtexec_latency,
    trtexec_available,
)

SAMPLE = """\
[I] === Performance summary ===
[I] Throughput: 245.3 qps
[I] Latency: min = 4.0 ms, max = 4.6 ms, mean = 4.10 ms, median = 4.05 ms
[I] GPU Compute Time: min = 3.9 ms, max = 4.5 ms, mean = 4.02 ms, median = 3.98 ms, percentile(99%) = 4.40 ms
"""


def test_build_cmd_fp16():
    cmd = build_trtexec_cmd("m.onnx", precision="fp16")
    assert "--onnx=m.onnx" in cmd
    assert "--fp16" in cmd
    assert "--int8" not in cmd
    assert any(a.startswith("--iterations=") for a in cmd)


def test_build_cmd_int8_keeps_fp16_fallback():
    cmd = build_trtexec_cmd("m.onnx", precision="int8")
    assert "--int8" in cmd
    assert "--fp16" in cmd  # FP16 fallback for non-INT8 layers


def test_build_cmd_fp32_has_no_precision_flag():
    cmd = build_trtexec_cmd("m.onnx", precision="fp32")
    assert "--fp16" not in cmd
    assert "--int8" not in cmd


def test_build_cmd_engine_path_optional():
    assert not any(a.startswith("--saveEngine=") for a in build_trtexec_cmd("m.onnx"))
    cmd = build_trtexec_cmd("m.onnx", engine_path="e.plan")
    assert "--saveEngine=e.plan" in cmd


def test_parse_latency_extracts_gpu_compute():
    out = parse_trtexec_latency(SAMPLE)
    assert abs(out["mean_ms"] - 4.02) < 1e-6
    assert abs(out["median_ms"] - 3.98) < 1e-6
    assert abs(out["p99_ms"] - 4.40) < 1e-6
    assert abs(out["qps"] - 245.3) < 1e-6


def test_parse_latency_no_match_is_none():
    out = parse_trtexec_latency("no perf here")
    assert out["mean_ms"] is None and out["median_ms"] is None
    assert out["p99_ms"] is None and out["qps"] is None


def test_trtexec_available_returns_bool():
    assert isinstance(trtexec_available(), bool)
