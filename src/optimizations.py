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
        # mode="reduce-overhead" tente d'utiliser CUDA Graphs en interne.
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except Exception as e:
            print(f"[Opt] Erreur avec reduce-overhead, essai avec default : {e}")
            model = torch.compile(model)
        return model, exec_context

    elif opt_name == "tensorrt":
        print("[Opt] Compilation avec Torch-TensorRT (FP16)...")
        try:
            import torch_tensorrt
            print("[Opt] /!\\ L'export direct TorchVision -> TensorRT est complexe à cause du control flow dynamique (NMS, RoIAlign).")
            # Tentative de compilation basique pour du shape statique
            # model = torch_tensorrt.compile(model, 
            #     inputs=[torch_tensorrt.Input((1, 3, 640, 640), dtype=torch.float32)],
            #     enabled_precisions={torch.float16}
            # )
            print("[Opt] Placeholder: nécessitera de modifier l'export du graphe RCNN pour Colab.")
        except ImportError:
            print("[Opt] ERREUR : torch-tensorrt non installé. Utilisez --opt none ou installez-le via pip.")
        return model, exec_context

    elif opt_name == "amp_compile":
        print("[Opt] PyTorch AMP + torch.compile...")
        exec_context = torch.autocast(device_type=device.type, dtype=torch.float16)
        try:
            model = torch.compile(model, mode="reduce-overhead")
        except:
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
