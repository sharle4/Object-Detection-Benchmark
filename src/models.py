import torch
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
)

def load_model(model_name: str, device: torch.device) -> torch.nn.Module:
    """
    Charge le modèle. Les poids sont verrouillés sur la version explicite COCO_V1 
    pour garantir une baseline de recherche stricte et indiscutable (évite l'ambiguïté de DEFAULT).
    """
    if model_name == "faster_rcnn_r50":
        model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=640, max_size=640)
    elif model_name == "faster_rcnn_r50_v2":
        model = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1, min_size=640, max_size=640)
    elif model_name == "mask_rcnn_r50":
        model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1, min_size=640, max_size=640)
    else:
        raise ValueError(f"Modèle non supporté : {model_name}")
    
    model.eval()
    return model.to(device)

def inject_profiling_hooks(model: torch.nn.Module):
    """
    Injecte des hooks pour délimiter les sous-modules.
    Utilise torch.cuda.nvtx pour l'analyse fine (Nsight) avec un overhead minimal,
    et record_function pour l'extraction via torch.profiler.
    """
    def pre_hook(name: str):
        def hook(module, input):
            torch.cuda.nvtx.range_push(name)
            module._record_ctx = torch.profiler.record_function(name)
            module._record_ctx.__enter__()
        return hook

    def post_hook():
        def hook(module, input, output):
            if hasattr(module, '_record_ctx'):
                module._record_ctx.__exit__(None, None, None)
            torch.cuda.nvtx.range_pop()
        return hook

    if hasattr(model, 'backbone'):
        if hasattr(model.backbone, 'body'):
            model.backbone.body.register_forward_pre_hook(pre_hook("Backbone"))
            model.backbone.body.register_forward_hook(post_hook())
        if hasattr(model.backbone, 'fpn'):
            model.backbone.fpn.register_forward_pre_hook(pre_hook("FPN"))
            model.backbone.fpn.register_forward_hook(post_hook())
            
    if hasattr(model, 'rpn'):
        model.rpn.register_forward_pre_hook(pre_hook("RPN"))
        model.rpn.register_forward_hook(post_hook())
        
    if hasattr(model, 'roi_heads'):
        model.roi_heads.register_forward_pre_hook(pre_hook("RoI_Heads"))
        model.roi_heads.register_forward_hook(post_hook())
