"""DETR-family inference-acceleration levers (Part 2 optimization experiments).

Each module implements ONE technique targeting a Part 1 bottleneck:
  - conv_bn_fold : fold Conv2d + FrozenBatchNorm2d (backbone spends 28-32% of
                   its time in never-folded FrozenBN; ~13-14 ms/img, ~0 after).
  - amp_fp16     : FP16 autocast / half() (T4 Tensor Cores idle under FP32).
  - msda_kernel  : compiled MultiScaleDeformableAttention (Deformable DETR only).
  - torch_compile: torch.compile reduce-overhead / CUDA graphs.
  - cuda_graphs  : manual CUDA Graph capture (batch=1 stretch goal).

See run_matrix.py for the (model x technique) benchmark matrix.
"""
