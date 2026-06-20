"""Shared, model-agnostic optimization building blocks for the YOLO S3 phase.

Each utility changes exactly one elementary brick of the inference pipeline:

    conv_bn_fusion  -> folds BatchNorm into the preceding Conv (kills the
                       cudnn_batch_norm kernel; algebra via fuse_conv_bn_eval)
    amp_wrapper     -> runs Conv/Linear in FP16 on the Tensor Cores (autocast)
    cuda_graph_wrapper -> records the kernel-launch sequence once and replays it
                       (kills the per-kernel CPU launch overhead)

torch.compile is applied directly in the per-model optimize.py scripts (it needs
no wrapper — it returns an nn.Module-compatible OptimizedModule).
"""
from .conv_bn_fusion import count_fused_pairs, fuse_conv_bn
from .amp_wrapper import AMPWrapper
from .cuda_graph_wrapper import CUDAGraphWrapper

__all__ = ["count_fused_pairs", "fuse_conv_bn", "AMPWrapper", "CUDAGraphWrapper"]
