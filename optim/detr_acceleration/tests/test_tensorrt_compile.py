"""Torch-free unit tests for tensorrt_compile pure helpers (local bar)."""
from optim.detr_acceleration.tensorrt_compile import (
    build_modelopt_quant_config,
    int8_layer_filter,
    modelopt_available,
    tensorrt_available,
)


def test_int8_layer_filter_backbone_is_int8():
    assert int8_layer_filter("model.backbone")
    assert int8_layer_filter("model.backbone.conv_encoder.model.embedder.convolution")


def test_int8_layer_filter_head_is_fp16():
    assert not int8_layer_filter("model.encoder.layers.0.self_attn.out_proj")
    assert not int8_layer_filter("model.decoder.layers.5")
    assert not int8_layer_filter("class_labels_classifier")
    assert not int8_layer_filter("bbox_predictor")


def test_int8_layer_filter_prefix_dot_guard():
    # a sibling whose name merely starts with the prefix string must NOT match
    assert not int8_layer_filter("model.backbone_extra.conv")


def test_build_modelopt_quant_config_disables_non_backbone():
    names = ["model.backbone.conv1", "model.encoder.layer0", "bbox_predictor"]
    cfg = build_modelopt_quant_config(names)
    qc = cfg["quant_cfg"]
    assert qc["model.encoder.layer0*"]["enable"] is False
    assert qc["bbox_predictor*"]["enable"] is False
    # backbone module is left on the default (INT8) path — no disable entry
    assert "model.backbone.conv1*" not in qc


def test_build_modelopt_quant_config_has_default_int8_spec():
    cfg = build_modelopt_quant_config([])
    assert "quant_cfg" in cfg and "algorithm" in cfg


def test_availability_probes_return_bool_without_raising():
    assert isinstance(tensorrt_available(), bool)
    assert isinstance(modelopt_available(), bool)
