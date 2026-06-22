import torch
from torchvision.datasets import CocoDetection
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import os

def worker_init_fn(worker_id):
    """
    Assure le déterminisme des workers du DataLoader en forçant la seed
    avec le worker_id.
    """
    worker_seed = torch.initial_seed() % 2**32
    import numpy as np
    import random
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def collate_fn(batch):
    """
    Regroupe les images et les cibles pour le DataLoader de détection d'objets.
    """
    return tuple(zip(*batch))

def get_deterministic_dataloader(root: str, annFile: str, num_images: int = 2000, batch_size: int = 1, seed: int = 42) -> DataLoader:
    """
    Charge le dataset COCO val2017 et retourne un DataLoader strictement déterministe.
    Utilise un Subset fixé via un Generator PyTorch.
    """
    if not os.path.exists(root) or not os.path.exists(annFile):
        raise FileNotFoundError(f"Dataset COCO introuvable.\nAssurez-vous que les répertoires {root} et {annFile} existent.\nUtilisez bash run_colab.sh pour les télécharger.")
        
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    dataset = CocoDetection(root=root, annFile=annFile, transform=transform)
    
    if len(dataset) < num_images:
        raise ValueError(f"Le dataset contient moins de {num_images} images.")

    # Création du Subset fixe via un générateur déterministe
    generator = torch.Generator().manual_seed(seed)
    
    # Sélection aléatoire mais déterministe
    indices = torch.randperm(len(dataset), generator=generator)[:num_images].tolist()
    subset = Subset(dataset, indices)
    
    dl_generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        worker_init_fn=worker_init_fn,
        generator=dl_generator,
        collate_fn=collate_fn
    )
    
    return dataloader
