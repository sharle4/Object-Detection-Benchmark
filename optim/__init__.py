import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.fusion as fusion
import os
import numpy as np
from typing import List, Dict, Tuple


# =============================================================================
# ONNX Export Wrapper
# =============================================================================

class _OnnxExportWrapper(nn.Module):
    """
    Adapte l'interface Torchvision list[Tensor] -> list[dict] en
    Tensor -> tuple pour l'export ONNX statique.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor):
        outputs = self.model([x])
        out = outputs[0]
        if "masks" in out:
            return out["boxes"], out["labels"], out["scores"], out["masks"]
        return out["boxes"], out["labels"], out["scores"]


# =============================================================================
# TensorRT Inference Model (ORT + TRT EP avec io_binding)
# =============================================================================

class TensorRTModel(nn.Module):
    """
    Wrapper d'inférence ONNX Runtime (TensorRT EP / CUDA EP fallback).

    Pipeline :
    ┌────────────────────────────────────────────────────────────┐
    │  PyTorch GPU → resize 640×640 → cpu().numpy()             │
    │  session.run() (ORT compute via TRT EP ou CUDA EP)        │
    │  NumPy outputs → torch.from_numpy().to(device)            │
    │  Rescaling BBox 640×640 → coordonnées originales          │
    └────────────────────────────────────────────────────────────┘

    Note : io_binding (zéro-copie GPU) a été testé mais produit des
    résultats corrompus avec ORT 1.26 + CUDA EP + outputs dynamiques.
    session.run() ajoute ~1ms de D2H pour l'input, acceptable vs ~50ms
    de compute. Le rescaling boxes corrige le décalage entre l'espace
    640×640 du graphe ONNX et la résolution originale de l'image.
    """

    _INPUT_SIZE: int = 640  # Taille fixe d'entrée pour le moteur TRT

    def __init__(self, session, device: torch.device, has_masks: bool = False):
        super().__init__()
        self.session = session
        self.device = device
        self.has_masks = has_masks
        self.input_name: str = session.get_inputs()[0].name
        self.output_names: List[str] = [o.name for o in session.get_outputs()]
        self._device_id: int = device.index if device.index is not None else 0

    @torch.no_grad()
    def forward(self, images: List[torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        """
        Interface identique aux modèles Torchvision :
          Input  : list[Tensor(3, H, W)]  (images sur GPU)
          Output : list[dict{"boxes", "labels", "scores"[, "masks"]}]

        Utilise session.run() (NumPy) au lieu de io_binding car ce dernier
        produit des résultats corrompus avec ORT 1.26 + CUDA EP + outputs
        dynamiques. L'overhead D2H pour l'input (~1ms) est acceptable
        comparé au compute (~50ms).
        """
        img = images[0]  # batch_size=1 garanti par le pipeline
        orig_h, orig_w = img.shape[1], img.shape[2]

        # --- Pré-traitement : resize à taille fixe 640×640 ---
        # Le modèle ONNX a été tracé avec un input (3, 640, 640).
        # Le GeneralizedRCNNTransform interne est figé sur cette géométrie :
        # ses constantes de rescaling (original_image_sizes) sont gelées à (640, 640).
        img_resized = F.interpolate(
            img.unsqueeze(0),
            size=(self._INPUT_SIZE, self._INPUT_SIZE),
            mode='bilinear',
            align_corners=False,
        ).squeeze(0)

        # --- Inférence via session.run (fiable, testé) ---
        # Synchronize pour garantir que F.interpolate est terminé avant le D2H
        torch.cuda.synchronize()
        img_np = img_resized.cpu().numpy()
        outputs = self.session.run(None, {self.input_name: img_np})

        # Convertir les sorties NumPy → tenseurs PyTorch GPU
        boxes = torch.from_numpy(outputs[0]).to(self.device)
        labels = torch.from_numpy(outputs[1]).to(self.device)
        scores = torch.from_numpy(outputs[2]).to(self.device)

        # --- Post-traitement : rescaling des coordonnées ---
        # Remise à l'échelle des BBox : 640×640 → (H_orig, W_orig)
        # Les boxes sont [x1, y1, x2, y2] dans l'espace 640×640 du graphe ONNX.
        if boxes.numel() > 0:
            scale_x = orig_w / self._INPUT_SIZE
            scale_y = orig_h / self._INPUT_SIZE
            boxes[:, 0::2] *= scale_x  # x1, x2
            boxes[:, 1::2] *= scale_y  # y1, y2

        result: Dict[str, torch.Tensor] = {
            "boxes": boxes,
            "labels": labels,
            "scores": scores,
        }

        # Rescaling des masques (Mask R-CNN) vers la résolution originale
        if self.has_masks and len(outputs) > 3:
            masks = torch.from_numpy(outputs[3]).to(self.device)
            if masks.numel() > 0:
                masks = F.interpolate(
                    masks.float(),
                    size=(orig_h, orig_w),
                    mode='bilinear',
                    align_corners=False,
                )
            result["masks"] = masks

        # Synchronisation CUDA : garantir que les H2D copies (from_numpy→GPU)
        # sont terminées avant les torch.cuda.Event du benchmark de latence.
        torch.cuda.synchronize()

        return [result]



# =============================================================================
# ONNX Export
# =============================================================================

def _export_to_onnx(model: nn.Module, model_name: str, device: torch.device) -> str:
    """
    Exporte le modèle de détection Torchvision vers ONNX.

    Points critiques :
    - Opset 17 : le plus stable pour NonMaxSuppression et RoIAlign avec ORT+TRT.
      L'opset 18 introduit des changements d'opérateurs qui cassent certaines
      versions d'ORT sur Colab.
    - dynamic_axes sur dim 0 des sorties : le nombre de détections N varie
      selon l'image (score threshold + NMS). Sans cela, TRT fixe N à la
      valeur observée pendant l'export et crash en inférence réelle.
    - Input fixe (3, 640, 640) : correspond à min_size=max_size=640 du modèle.
      Le TensorRTModel pré-resize toutes les images à cette taille.
    """
    cache_dir = f"outputs/tensorrt_cache/{model_name}"
    os.makedirs(cache_dir, exist_ok=True)
    onnx_path = os.path.join(cache_dir, f"{model_name}.onnx")

    if os.path.exists(onnx_path):
        print(f"[TRT] Modèle ONNX en cache : {onnx_path}")
        return onnx_path

    print(f"[TRT] Export ONNX vers {onnx_path}...")
    wrapper = _OnnxExportWrapper(model).eval().to(device)
    dummy_input = torch.rand(3, 640, 640, device=device)

    has_masks = "mask" in model_name
    output_names = ["boxes", "labels", "scores"]
    # Axes dynamiques : la dimension 0 de chaque sortie (nombre de détections)
    # est variable car elle dépend du NMS. Déclaration obligatoire sinon
    # TensorRT fige la dimension et l'inférence crash.
    dynamic_axes: Dict[str, Dict[int, str]] = {
        "boxes": {0: "num_detections"},
        "labels": {0: "num_detections"},
        "scores": {0: "num_detections"},
    }
    if has_masks:
        output_names.append("masks")
        dynamic_axes["masks"] = {0: "num_detections"}

    try:
        torch.onnx.export(
            wrapper,
            dummy_input,
            onnx_path,
            opset_version=17,
            input_names=["input"],
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            # dynamo=False : force l'exporteur legacy (TorchScript trace).
            # Le nouvel exporteur dynamo (défaut PyTorch >= 2.5) utilise
            # torch.export.export qui échoue sur les R-CNN car le NMS
            # produit des shapes data-dependent que torch.export ne peut
            # pas garder (GuardOnDataDependentSymNode).
            dynamo=False,
        )
        size_mb = os.path.getsize(onnx_path) / 1e6
        print(f"[TRT] ✓ Export ONNX réussi ({size_mb:.1f} MB)")
    except Exception as e:
        print(f"[TRT] ✗ Échec de l'export ONNX : {e}")
        raise

    return onnx_path


# =============================================================================
# ORT + TRT Session Creation
# =============================================================================

def _create_ort_trt_session(onnx_path: str, device: torch.device, model_name: str):
    """
    Crée une session ONNX Runtime avec TensorRT EP (FP16) + cache d'engine.

    Configuration matérielle T4 (Colab) :
    - FP16 activé → exploite les Tensor Cores du T4 pour un speedup ~2×
    - Workspace 4 GB → marge nécessaire pour la compilation des grands
      sous-graphes convolutifs (ResNet50-FPN) sans OOM sur les 16 GB VRAM du T4
    - Cache d'engine persistant → évite la recompilation TRT (~2-5 min)
    - Fallback CUDA EP → les ops non supportées par TRT (NMS custom,
      torchvision::nms, etc.) s'exécutent nativement en CUDA
    """
    import onnxruntime as ort

    device_id = device.index if device.index is not None else 0
    cache_dir = f"outputs/tensorrt_cache/{model_name}"
    engine_cache = os.path.join(cache_dir, "engines")
    timing_cache = os.path.join(cache_dir, "timing")
    os.makedirs(engine_cache, exist_ok=True)
    os.makedirs(timing_cache, exist_ok=True)

    trt_options = {
        "device_id": device_id,
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": engine_cache,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": timing_cache,
        # 4 GB workspace : valeur calibrée pour le T4 (16 GB VRAM).
        # Trop petit → TRT ne peut pas compiler certains sous-graphes.
        # Trop grand → OOM pendant la phase de compilation du builder.
        "trt_max_workspace_size": 4294967296,  # 4 GB exactement
        "trt_builder_optimization_level": 3,
    }

    providers = [
        ("TensorrtExecutionProvider", trt_options),
        ("CUDAExecutionProvider", {"device_id": device_id}),
    ]

    print("[TRT] Création de la session ORT (TensorRT EP + CUDA EP fallback)...")
    print("[TRT] ⏳ Première exécution : la compilation TRT peut prendre 2-5 min.")

    try:
        session = ort.InferenceSession(onnx_path, providers=providers)
        active = session.get_providers()
        print(f"[TRT] Providers actifs : {active}")

        if "TensorrtExecutionProvider" in active:
            print("[TRT] ✓ TensorRT EP actif — FP16 activé, cache d'engine configuré.")
        else:
            print("[TRT] ⚠ TensorRT EP non actif, fallback sur CUDA EP.")
            print("[TRT]   Vérifiez que onnxruntime-gpu est installé avec le support TRT.")

        return session
    except Exception as e:
        print(f"[TRT] ✗ Erreur session TRT+CUDA : {e}")
        print("[TRT] Tentative fallback CUDA EP uniquement...")
        session = ort.InferenceSession(
            onnx_path,
            providers=[("CUDAExecutionProvider", {"device_id": device_id})],
        )
        print(f"[TRT] Fallback actif : {session.get_providers()}")
        return session


# =============================================================================
# Optimisation Dispatcher
# =============================================================================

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
        print("[Opt] Optimisation TensorRT via ONNX Runtime + TRT Execution Provider...")
        # Architecture : Export ONNX → Session ORT (TRT EP FP16) → TensorRTModel (io_binding)
        # Le TRT EP partitionne automatiquement le graphe : les sous-graphes supportés
        # (convolutions, BN, activations) sont compilés en moteurs TRT FP16,
        # les opérations dynamiques (NMS, RoIAlign custom) basculent sur CUDA EP.
        try:
            onnx_path = _export_to_onnx(model, model_name, device)
            session = _create_ort_trt_session(onnx_path, device, model_name)
            has_masks = "mask" in model_name
            model = TensorRTModel(session, device, has_masks)
            print("[Opt] ✓ Pipeline TensorRT prêt (io_binding activé).")
        except Exception as e:
            print(f"[Opt] ✗ TensorRT échoué ({e}). Repli sur baseline PyTorch Eager.")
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
