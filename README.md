# Ultra-High-Speed Object Detection via Aggressive Quantization and Inference Optimization

## Suite de Profiling & Micro-Benchmarking

Ce dépôt héberge une suite académique d'évaluation et de profilage pour les architectures de détection d'objets (Faster R-CNN, Mask R-CNN). Conçu pour garantir une reproductibilité stricte sur Google Colab (GPU NVIDIA T4), ce pipeline isole de manière chirurgicale les phases de latence pure, d'évaluation de la précision (mAP), et d'analyse micro-architecturale.

### 📚 Architecture du Projet

Le repository suit un design pattern modulaire strict :

| Module | Rôle |
|--------|------|
| `utils/data.py` | Gestion déterministe du dataset COCO val2017 (Subset 2000 images, `worker_init_fn`). |
| `models/__init__.py` | Initialisation des modèles et injection ciblée des balises `torch.cuda.nvtx`. |
| `utils/profiling.py` | Cœur analytique : Latence (`torch.cuda.Event`), mAP (`pycocotools`), et Macro-Profiling. |
| `utils/__init__.py` | Exportation standardisée des JSON et génération de graphiques académiques. |
| `main.py` | Orchestrateur CLI séquençant les opérations. |
| `run_colab.sh` | Wrapper Bash gérant le téléchargement COCO et l'environnement Nsight Systems. |

### 🚀 Installation et Démarrage Rapide (Google Colab)

> [!IMPORTANT]  
> Ce pipeline requiert impérativement l'allocation d'un environnement GPU (`T4`).

#### 1. Configuration Initiale

> [!NOTE]  
> L'environnement Google Colab Standard n'offre pas d'accès direct au terminal natif. Toutes les commandes listées ici doivent être exécutées directement **depuis une cellule du Notebook Jupyter**, en les préfixant par un point d'exclamation (`!`).

Dans une première cellule Colab, exécutez la commande suivante pour convertir les fins de ligne Windows (CRLF) vers Unix (LF), afin d'éviter toute corruption Bash :

```bash
!sed -i 's/\r$//' run_colab.sh
```

Ensuite, exécutez le script d'initialisation pour télécharger le dataset COCO et configurer les outils NVIDIA :

```bash
!bash run_colab.sh
```

#### 2. Exécution du Pipeline Complet

Pour lancer le benchmarking exhaustif (Warmup, Latence, mAP, Profiling) sur l'ensemble des modèles :

```bash
!python main.py \
    --coco-root ./val2017 \
    --coco-ann ./annotations/instances_val2017.json \
    --model all
```

Les résultats seront agrégés sous `outputs/` au format JSON et PNG (graphiques).

#### 3. Analyse Micro-Architecturale avec Nsight Systems

Pour une analyse descendante (Hardware) et identifier la répartition des charges mémoire/calcul (*compute-bound* vs *memory-bound*), utilisez l'outil officiel NVIDIA :

```bash
!nsys profile \
    -t cuda,nvtx,osrt \
    -o /content/nsys_report \
    --force-overwrite true \
    python main.py --coco-root ./val2017 --coco-ann ./annotations/instances_val2017.json --model faster_rcnn_r50 --nsys
```

> [!NOTE]  
> Le fichier généré `nsys_report.nsys-rep` doit être téléchargé et ouvert en local via l'interface **NVIDIA Nsight Systems UI**. Les balises NVTX vous permettront de filtrer visuellement les phases (Backbone, FPN, RPN, etc.).

### ⚙️ Options du CLI (Interface Ligne de Commande)

Le module `main.py` expose les arguments suivants :

- `--model` : Modèle cible (`faster_rcnn_r50`, `faster_rcnn_r50_v2`, `mask_rcnn_r50`, ou `all`).
- `--coco-root` : (Requis) Chemin d'accès au dossier contenant les images JPEG.
- `--coco-ann` : (Requis) Chemin d'accès au fichier JSON d'annotations COCO.
- `--output-dir` : Dossier d'exportation (défaut : `outputs`).
- `--num-images` : Taille du subset (défaut : `2000`).
- `--warmup` : Itérations d'initialisation (défaut : `50`).
- `--mock` : Exécution rapide sur 5 images pour valider l'intégrité du pipeline.
- `--nsys` : Profiling optimisé pour Nsys (Warmup : 10 itérations, Mesure : 15 images).

### 📝 Exportation Standardisée
Afin de faciliter la mise en commun des données, le format d'export JSON est figé et strictement contrôlé par `utils/__init__.py`.
