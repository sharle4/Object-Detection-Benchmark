"""Local drift guard: the two tools' config lists stay within KNOWN_CONFIGS.

Runs with no torch (op_configs / run_matrix / profile_ops import torch lazily).
"""
from optim.detr_acceleration.op_configs import KNOWN_CONFIGS
from optim.detr_acceleration.profile_ops import PROFILED_CONFIGS
from optim.detr_acceleration.run_matrix import BASE_CONFIGS


def test_base_configs_are_known():
    assert set(BASE_CONFIGS) <= set(KNOWN_CONFIGS)


def test_profiled_configs_are_known_and_skip_baseline():
    assert set(PROFILED_CONFIGS) <= set(KNOWN_CONFIGS)
    assert "baseline" not in PROFILED_CONFIGS


def test_no_duplicate_configs():
    for lst in (KNOWN_CONFIGS, BASE_CONFIGS, PROFILED_CONFIGS):
        assert len(lst) == len(set(lst))


def test_trt_configs_are_known_but_not_in_matrix():
    # +trt / +trt-int8 are understood by build_config_model (KNOWN_CONFIGS) but
    # are NOT matrix configs: installing torch_tensorrt swaps torch/torchvision
    # on Colab and breaks model loading, so TRT can't share the matrix runtime
    # (the #3-MSDA class). Measured standalone via verify_trt / ONNX->trtexec.
    assert "+trt" in KNOWN_CONFIGS
    assert "+trt-int8" in KNOWN_CONFIGS
    assert "+trt" not in BASE_CONFIGS
    assert "+trt-int8" not in BASE_CONFIGS
