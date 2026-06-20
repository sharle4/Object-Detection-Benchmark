import torch
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Tuple
from tqdm import tqdm
import numpy as np
import os

def run_warmup(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, exec_context: Any, iters: int = 50):
    """
    Phase 1 : Warmup de la GPU, des allocateurs et de cuDNN.
    """
    print(f"[Warmup] Démarrage de {iters} itérations...")
    iterator = iter(dataloader)
    with torch.no_grad():
        for _ in tqdm(range(iters), desc="Warmup"):
            try:
                images, _ = next(iterator)
            except StopIteration:
                iterator = iter(dataloader)
                images, _ = next(iterator)
            
            images = [img.to(device) for img in images]
            with exec_context:
                model(images)
    torch.cuda.synchronize()
    print("[Warmup] Terminé.")

def run_latency_benchmark(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, exec_context: Any, num_images: int) -> Tuple[float, float, float]:
    """
    Phase 2a : Benchmarking Brut (Latence pure).
    Aucun transfert D2H pour ne pas polluer les temps de calcul.
    """
    print(f"[Latence] Profiling de la latence sur {num_images} images...")
    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_images)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(num_images)]
    
    iterator = iter(dataloader)
    
    with torch.no_grad():
        for i in tqdm(range(num_images), desc="Latence"):
            images, _ = next(iterator)
            images = [img.to(device) for img in images]
            
            start_events[i].record()
            with exec_context:
                model(images)
            end_events[i].record()
            
    torch.cuda.synchronize()
    
    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    
    p50 = float(np.percentile(times, 50))
    p90 = float(np.percentile(times, 90))
    p99 = float(np.percentile(times, 99))
    
    print(f"[Latence] P50: {p50:.2f}ms | P90: {p90:.2f}ms | P99: {p99:.2f}ms")
    return p50, p90, p99

def run_map_benchmark(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, exec_context: Any) -> float:
    """
    Phase 2b : Benchmarking Précision (mAP).
    Utilise pycocotools pour l'évaluation.
    """
    print("[mAP] Évaluation de la précision (mAP) en cours...")
    from pycocotools.cocoeval import COCOeval
    
    coco_gt = dataloader.dataset.dataset.coco
    results = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="mAP Inference"):
            images = [img.to(device) for img in images]
            with exec_context:
                predictions = model(images)
            
            # Transfert D2H pour évaluation
            for target, pred in zip(targets, predictions):
                if isinstance(target, list) and len(target) > 0:
                    image_id = target[0]['image_id']
                elif isinstance(target, dict):
                    image_id = target.get('image_id', 0)
                else:
                    continue
                
                boxes = pred['boxes'].cpu().numpy()
                scores = pred['scores'].cpu().numpy()
                labels = pred['labels'].cpu().numpy()
                
                for box, score, label in zip(boxes, scores, labels):
                    x1, y1, x2, y2 = box
                    w = x2 - x1
                    h = y2 - y1
                    results.append({
                        "image_id": int(image_id),
                        "category_id": int(label),
                        "bbox": [float(x1), float(y1), float(w), float(h)],
                        "score": float(score)
                    })
                    
    if not results:
        print("[mAP] Aucune prédiction trouvée, mAP = 0.0")
        return 0.0
        
    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    
    # Mapper les indices du Subset vers les vrais COCO image IDs.
    # CocoDetection.ids = list(sorted(coco.imgs.keys())) — c'est cet ordre
    # qui est utilisé par __getitem__ et donc par target[0]['image_id'].
    # Bug précédent : coco_gt.dataset['images'][idx] indexe le JSON brut
    # qui n'est PAS trié par ID → mismatch avec les predictions.
    coco_dataset = dataloader.dataset.dataset  # unwrap Subset → CocoDetection
    original_img_ids = [coco_dataset.ids[idx] for idx in dataloader.dataset.indices]
    coco_eval.params.imgIds = original_img_ids
    
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    
    map_score = coco_eval.stats[0] # mAP @ IoU=0.50:0.95
    print(f"[mAP] Résultat mAP: {map_score:.4f}")
    return float(map_score)

def run_macro_profiling(model: torch.nn.Module, dataloader: DataLoader, device: torch.device, exec_context: Any, num_images: int = 100, output_dir: str = "outputs", skip_cuda_profiler: bool = False) -> Dict[str, float]:
    """
    Phase 3 : Macro-Profiling avec torch.profiler.
    Analyse les temps des sous-modules et extrait le Top 5 des opérations.
    """
    print(f"[Macro-Profiling] Démarrage sur {num_images} images...")
    iterator = iter(dataloader)
    
    tensorboard_trace_dir = os.path.join(output_dir, "tensorboard")
    os.makedirs(tensorboard_trace_dir, exist_ok=True)

    activities = [torch.profiler.ProfilerActivity.CPU]
    if not skip_cuda_profiler:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(tensorboard_trace_dir)
    ) as prof:
        with torch.no_grad():
            for _ in tqdm(range(num_images), desc="Macro Profiling"):
                try:
                    images, _ = next(iterator)
                except StopIteration:
                    iterator = iter(dataloader)
                    images, _ = next(iterator)
                
                images = [img.to(device) for img in images]
                with exec_context:
                    model(images)
                prof.step()
                
    key_averages = prof.key_averages()
    
    macro_ms = {
        "backbone": 0.0,
        "fpn": 0.0,
        "rpn": 0.0,
        "roi_head": 0.0,
        "post_process": 0.0 
    }
    
    print("\n[Macro-Profiling] --- Top 5 Opérations PyTorch les plus coûteuses ---")
    sort_by = "cpu_time_total" if skip_cuda_profiler else "cuda_time_total"
    print(key_averages.table(sort_by=sort_by, row_limit=5))
    
    for evt in key_averages:
        name = evt.key
        
        # Récupération robuste du temps matériel
        cuda_time_us = 0.0
        for attr in ["cuda_time_total", "device_time_total"]:
            if hasattr(evt, attr):
                cuda_time_us = getattr(evt, attr)
                break
        cuda_time_ms = cuda_time_us / 1000.0 / num_images
        
        if name == "Backbone":
            macro_ms["backbone"] = cuda_time_ms
        elif name == "FPN":
            macro_ms["fpn"] = cuda_time_ms
        elif name == "RPN":
            macro_ms["rpn"] = cuda_time_ms
        elif name == "RoI_Heads":
            macro_ms["roi_head"] = cuda_time_ms

    return macro_ms
