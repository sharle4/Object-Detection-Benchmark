"""One-stage dense detection models.

Modules:
- retinanet_r50  -- torchvision RetinaNet R50 (anchor-based, focal loss, ICCV'17)
- retinanet_r101 -- ResNet-101 backbone (head untrained, speed only)
- fcos_r50       -- torchvision FCOS R50 (anchor-free, centerness, ICCV'19)
- efficientdet_d4/d5/d6 -- effdet EfficientDet (BiFPN, MBConv, CVPR'20)

Each module exposes the same protocol:
    load_model(device)   -- returns the model in eval() on `device`, 640x640 input
    preprocess(sample)   -- COCO sample -> CPU input tensor
    collate(inputs, dev) -- list of CPU tensors -> device input batch
    postprocess(raw, orig_size) -> {"boxes","labels","scores"}
    load_model_eval(device), preprocess_eval(), postprocess_eval() for MAP eval
"""
