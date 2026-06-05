import torch
import torch.nn as nn
import torch.nn.utils.fusion as fusion

def apply_optimizations(model: torch.nn.Module, opt_name: str, device: torch.device):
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
        print("[Opt] Compilation TensorRT via ONNX Runtime (TensorrtExecutionProvider)...")
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError("[Opt] ERREUR : onnxruntime-gpu n'est pas installé.")
        
        print("[Opt] Export du modèle vers ONNX (cela peut prendre du temps)...")
        dummy_input = torch.randn(3, 640, 640, device=device)
        onnx_path = "temp_model.onnx"
        
        # L'export des RCNN nécessite l'opset 11 ou plus (on utilise l'opset 18 ici)
        # On force dynamo=False pour utiliser l'exporteur JIT hérité, car l'exporteur Dynamo
        # échoue sur le flux de contrôle dynamique (NMS) des modèles R-CNN.
        # On retire le batch size dynamique car il est fixé à 1.
        try:
            torch.onnx.export(
                model, 
                ([dummy_input],), 
                onnx_path, 
                opset_version=18,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['boxes', 'labels', 'scores'] if 'mask' not in model.__class__.__name__.lower() else ['boxes', 'labels', 'scores', 'masks'],
                dynamic_axes={'input': {1: 'height', 2: 'width'},
                              'boxes': {0: 'num_dets'},
                              'labels': {0: 'num_dets'},
                              'scores': {0: 'num_dets'}},
                dynamo=False
            )
        except TypeError:
            # Pour la compatibilité ascendante avec les anciennes versions de PyTorch ne supportant pas l'argument 'dynamo'
            torch.onnx.export(
                model, 
                ([dummy_input],), 
                onnx_path, 
                opset_version=18,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['boxes', 'labels', 'scores'] if 'mask' not in model.__class__.__name__.lower() else ['boxes', 'labels', 'scores', 'masks'],
                dynamic_axes={'input': {1: 'height', 2: 'width'},
                              'boxes': {0: 'num_dets'},
                              'labels': {0: 'num_dets'},
                              'scores': {0: 'num_dets'}}
            )
        print("[Opt] Export ONNX terminé. Chargement dans ONNX Runtime avec TensorRT...")
        
        class ONNXWrapper(nn.Module):
            def __init__(self, onnx_file, device):
                super().__init__()
                self.device = device
                providers = [
                    ('TensorrtExecutionProvider', {
                        'device_id': 0,
                        'trt_fp16_enable': True,
                        'trt_engine_cache_enable': True,
                        'trt_engine_cache_path': './trt_cache'
                    }),
                    'CUDAExecutionProvider',
                    'CPUExecutionProvider'
                ]
                self.session = ort.InferenceSession(onnx_file, providers=providers)
                self.input_name = self.session.get_inputs()[0].name

            def forward(self, images):
                # Les images sont List[Tensor] (tenseur 3D), on extrait le premier élément pour ONNX
                # Attention: support batch size 1 ici pour faire simple
                x = images[0].cpu().numpy()
                ort_outs = self.session.run(None, {self.input_name: x})
                
                # Reconstruction du dictionnaire PyTorch attendu
                boxes = torch.tensor(ort_outs[0]).to(self.device)
                labels = torch.tensor(ort_outs[1]).to(self.device)
                scores = torch.tensor(ort_outs[2]).to(self.device)
                
                res = {'boxes': boxes, 'labels': labels, 'scores': scores}
                if len(ort_outs) > 3:
                    res['masks'] = torch.tensor(ort_outs[3]).to(self.device)
                    
                return [res]

        # On remplace le modèle original par le wrapper ONNX
        model = ONNXWrapper(onnx_path, device)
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

    else:
        raise ValueError(f"Optimisation non reconnue : {opt_name}")
