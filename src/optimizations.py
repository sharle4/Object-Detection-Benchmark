import torch
import torch.nn as nn
import torch.nn.utils.fusion as fusion
import os
import numpy as np

class TorchvisionONNXExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        outputs = self.model([x])
        out = outputs[0]
        if "masks" in out:
            return out["boxes"], out["labels"], out["scores"], out["masks"]
        return out["boxes"], out["labels"], out["scores"]

class ORTTRTInferenceWrapper(nn.Module):
    def __init__(self, session, device, has_masks=False):
        super().__init__()
        self.session = session
        self.device = device
        self.has_masks = has_masks
        self.input_name = session.get_inputs()[0].name

    def forward(self, images):
        img = images[0]
        img_np = np.ascontiguousarray(img.cpu().numpy())
        
        ort_inputs = {self.input_name: img_np}
        outputs_np = self.session.run(None, ort_inputs)
        
        boxes = torch.from_numpy(outputs_np[0]).to(self.device)
        labels = torch.from_numpy(outputs_np[1]).to(self.device)
        scores = torch.from_numpy(outputs_np[2]).to(self.device)
        
        res = {"boxes": boxes, "labels": labels, "scores": scores}
        if self.has_masks and len(outputs_np) > 3:
            res["masks"] = torch.from_numpy(outputs_np[3]).to(self.device)
            
        return [res]

def setup_ort_trt(model, model_name, device):
    import onnxruntime as ort
    
    onnx_path = f"outputs/onnx_models/{model_name}.onnx"
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    
    if not os.path.exists(onnx_path):
        print(f"[Opt] Exportation du modèle vers {onnx_path}...")
        wrapper = TorchvisionONNXExportWrapper(model).eval().to(device)
        dummy_input = torch.rand(3, 640, 640).to(device)
        
        has_masks = "mask" in model_name
        output_names = ["boxes", "labels", "scores"]
        if has_masks:
            output_names.append("masks")
            
        try:
            torch.onnx.export(
                wrapper, dummy_input, onnx_path,
                opset_version=18,
                input_names=["input"],
                output_names=output_names,
                do_constant_folding=True
            )
            print("[Opt] Exportation ONNX réussie.")
        except Exception as e:
            print(f"[Opt] Échec de l'exportation ONNX : {e}")
            print("[Opt] Repli sur la baseline PyTorch.")
            return model
            
    print("[Opt] Configuration de ONNX Runtime avec TensorRT Execution Provider...")
    cache_dir = f"outputs/ort_trt_cache/{model_name}"
    os.makedirs(os.path.join(cache_dir, "engines"), exist_ok=True)
    os.makedirs(os.path.join(cache_dir, "timing"), exist_ok=True)
    
    trt_options = {
        "device_id": device.index if device.index is not None else 0,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": os.path.join(cache_dir, "engines"),
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": os.path.join(cache_dir, "timing"),
        "trt_max_workspace_size": 4 * 1024 * 1024 * 1024,
        "trt_builder_optimization_level": 3,
    }
    
    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {"device_id": device.index if device.index is not None else 0}),
    ]
    
    try:
        session = ort.InferenceSession(onnx_path, providers=providers)
        active = session.get_providers()
        print(f"[Opt] Providers actifs : {active}")
        if "TensorrtExecutionProvider" not in active:
            print("[Opt] WARNING: TensorrtExecutionProvider non actif. Vérifiez ORT-GPU/TensorRT.")
        return ORTTRTInferenceWrapper(session, device, has_masks="mask" in model_name)
    except Exception as e:
        print(f"[Opt] Échec de la création de la session ORT : {e}")
        return model

def apply_optimizations(model: torch.nn.Module, opt_name: str, device: torch.device, model_name: str = "model"):
    """
    Applique l'optimisation matérielle ou logicielle spécifiée au modèle PyTorch.
    Retourne (modèle_optimisé, execution_context).
    """
    exec_context = torch.autocast(device_type=device.type, enabled=False)

    if opt_name == "none":
        print("[Opt] Aucune optimisation appliquée (Baseline PyTorch Eager).")
        return model, exec_context
        
    elif opt_name == "amp":
        print("[Opt] Activation de PyTorch AMP (Mixed Precision FP16).")
        # Sur T4/A100, autocast utilise les Tensor Cores pour les Conv2d/Linear.
        exec_context = torch.autocast(device_type=device.type, dtype=torch.float16)
        return model, exec_context

    elif opt_name == "fuse_bn":
        print("[Opt] Fusion des couches Conv2d et BatchNorm2d (Conv-BN Folding)...")
        # Helper récursif pour trouver les patterns Conv2d + BatchNorm2d
        def fuse_module(m):
            for name, child in m.named_children():
                if isinstance(child, nn.Sequential):
                    for i in range(len(child) - 1):
                        if isinstance(child[i], nn.Conv2d) and isinstance(child[i+1], nn.BatchNorm2d):
                            print(f"[Opt] Fusion de {name}[{i}] et {name}[{i+1}]")
                            fused = fusion.fuse_conv_bn_eval(child[i], child[i+1])
                            child[i] = fused
                            child[i+1] = nn.Identity() # Retire la BN du graphe
                # Pour les architectures où Conv et BN ne sont pas dans un Sequential mais liés (ex: ResNet Blocks)
                fuse_module(child)
                
        fuse_module(model)
        print("[Opt] Fusion terminée.")
        return model, exec_context

    elif opt_name == "compile":
        print("[Opt] Compilation du modèle avec torch.compile (Backend: Inductor)...")
        # torch.compile est disponible depuis PyTorch 2.0.
        # Attention : mode="reduce-overhead" active CUDA Graphs qui plante avec le flux dynamique des R-CNN.
        model = torch.compile(model)
        return model, exec_context

    elif opt_name == "tensorrt":
        print("[Opt] Compilation TensorRT via Torch-TensorRT (torch.compile)...")
        try:
            import torch_tensorrt
            # Compilation native du modèle PyTorch avec le backend torch_tensorrt.
            # Ce backend partitionne le graphe : les parties supportées sont compilées en moteurs TensorRT
            # tandis que les opérations dynamiques ou non-supportées (comme NMS ou RoIAlign) basculent
            # nativement sur PyTorch CUDA.
            model = torch.compile(model, backend="torch_tensorrt")
            print("[Opt] Modèle compilé avec succès via le backend torch_tensorrt.")
        except Exception as trt_err:
            print(f"[Opt] WARNING : Échec de la compilation avec Torch-TensorRT ({trt_err}).")
            print("[Opt] Repli sur torch.compile standard (Backend Inductor)...")
            model = torch.compile(model)
        return model, exec_context

    elif opt_name == "amp_compile":
        print("[Opt] PyTorch AMP + torch.compile...")
        exec_context = torch.autocast(device_type=device.type, dtype=torch.float16)
        # On évite reduce-overhead à cause de CUDAGraphs + R-CNN
        model = torch.compile(model)
        return model, exec_context

    elif opt_name == "amp_fuse_bn":
        print("[Opt] PyTorch AMP + Conv-BN Folding...")
        exec_context = torch.autocast(device_type=device.type, dtype=torch.float16)
        def fuse_module(m):
            for name, child in m.named_children():
                if isinstance(child, nn.Sequential):
                    for i in range(len(child) - 1):
                        if isinstance(child[i], nn.Conv2d) and isinstance(child[i+1], nn.BatchNorm2d):
                            child[i] = fusion.fuse_conv_bn_eval(child[i], child[i+1])
                            child[i+1] = nn.Identity()
                fuse_module(child)
        fuse_module(model)
        return model, exec_context

    elif opt_name == "ort_trt":
        print("[Opt] ONNX Runtime + TensorRT Execution Provider...")
        # L'exportation FP16 TensorRT est gérée par le provider, on garde le context de base PyTorch
        model = setup_ort_trt(model, model_name, device)
        return model, exec_context

    else:
        raise ValueError(f"Optimisation non reconnue : {opt_name}")
