"""Unit tests for the superfast plan (technique #8). Pure, torch-free, local."""
from optim.detr_acceleration.selective_amp import BACKBONE_PATH, ENCODER_PATH
from optim.detr_acceleration.superfast import DECODER_PATH, superfast_plan


def test_plan_small_models_amp_backbone_compile_whole_head():
    for cls in (
        "DetrForObjectDetection",
        "ConditionalDetrForObjectDetection",
        "DabDetrForObjectDetection",
    ):
        assert superfast_plan(cls) == {
            "amp": [BACKBONE_PATH],
            "compile": [ENCODER_PATH, DECODER_PATH],
        }


def test_plan_deformable_amps_encoder_compiles_decoder_only():
    assert superfast_plan("DeformableDetrForObjectDetection") == {
        "amp": [BACKBONE_PATH, ENCODER_PATH],
        "compile": [DECODER_PATH],
    }
