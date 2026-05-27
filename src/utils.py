import torch
import numpy as np
import random
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any

def set_deterministic_seeds(seed: int = 42):
    """
    Fixe toutes les seeds pour garantir un comportement strictement déterministe.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def export_json(data: Dict[str, Any], filepath: str):
    """
    Exporte le dictionnaire de résultats dans un fichier JSON, 
    en créant les répertoires si nécessaire.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4)

def format_standard_json(model_name: str, hardware: str, map_score: float, 
                         p50: float, p90: float, p99: float, 
                         macro_ms: Dict[str, float]) -> Dict[str, Any]:
    """
    Standardise l'export JSON pour respecter STRICTEMENT 
    le schéma requis par le groupe.
    """
    return {
        "model_name": model_name,
        "hardware": hardware,
        "metrics": {
            "mAP": map_score,
            "latency_ms": {
                "p50": p50,
                "p90": p90,
                "p99": p99
            }
        },
        "macro_profiling_ms": macro_ms
    }

def plot_macro_profiling(macro_ms: Dict[str, float], output_path: str):
    """
    Génère un Bar Chart des temps passés par sous-module.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")
    
    modules = list(macro_ms.keys())
    times = list(macro_ms.values())
    
    sns.barplot(x=modules, y=times, palette="viridis")
    plt.title("Temps d'inférence par sous-module (Macro-Profiling)", fontsize=14)
    plt.ylabel("Temps (ms)", fontsize=12)
    plt.xlabel("Sous-modules", fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
