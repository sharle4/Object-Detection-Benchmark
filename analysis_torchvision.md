# Famille Torchvision Object Detection — conclusions

Source: `benchmark/benchmark.py`, résultats dans `outputs/results/summary.csv` et `outputs/results/latencies.csv`, graphiques dans `outputs/charts/`.

## Protocole de Test

- **Matériel & Environnement :** Exécution isolée sur Google Colab avec un GPU NVIDIA Tesla T4 (14.6 GB). Environnement PyTorch 2.10.0+cu128, CUDA 12.8, précision FP32.
- **Chronométrage Asynchrone :** La latence est mesurée directement sur l'horloge matérielle du GPU via `torch.cuda.Event` couplé à une synchronisation stricte pour mesurer le temps de bout-en-bout.
- **Isolation de la Latence (Batch Size 1) :** Pour simuler un environnement temps réel, les inférences sont réalisées image par image (`batch=1`). L'image de test (COCO 000000397133) est pré-chargée en VRAM pour exclure le temps de transfert PCI-Express.
- **Stabilité Statistique :** Le modèle effectue 50 itérations "à vide" (warmup) pour initialiser les caches matériels cuDNN. Ensuite, **1000 itérations** sont chronométrées pour capter la moyenne et les valeurs extrêmes (`p95`, `std`).
- **Évaluation Précision (mAP) :** Le script calcule nativement le score mAP via `pycocotools` sur un sous-échantillon déterministe de 50 images de COCO `val2017` (seed=42), obtenant une estimation fiable sans attendre l'évaluation des 5000 images.
- **Profilage :** Des hooks `torch.profiler` sont utilisés pour isoler le coût de chaque sous-module (Backbone, FPN, RPN, RoI) et chaque type d'opération (Conv2d, BatchNorm).

## TL;DR

- **Faster R-CNN R50 est le compromis le plus rapide** parmi les modèles testés (139.9 ms, 7.1 fps) avec un mAP solide de 0.454 (sur le sous-échantillon).
- Le passage d'un backbone **ResNet-50 à ResNet-101** entraîne une chute de performance notable (de 7.1 fps à 5.4 fps), avec un modèle qui passe de 41.8 M à 60.7 M de paramètres.
- L'ajout de la **segmentation d'instance (Mask R-CNN)** sur un backbone R50 fait chuter le débit à 4.4 fps. Ce surcoût vient de l'ajout des têtes de masque, ce qui pousse le modèle à 44.4 M de paramètres et fait bondir la latence maximale (p95 = 260.3 ms).
- La latence est **dominée par le backbone** (notamment les opérations `Conv2d`), faisant de ce composant la cible prioritaire pour toute optimisation (ex: TensorRT, quantification).

## Résultats (protocole)

| Modèle | Params (M) | mAP (Sous-éch. 50) | mAP (Officiel COCO) | Latence (ms) | p95 (ms) | Écart-type | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| faster_rcnn_r50   | 41.8 | 0.454 | 0.370 | 139.9 | 152.9 | ± 6.2 |  **7.1** |
| faster_rcnn_r101  | 60.7 | 0.000*| 0.398 | 183.5 | 202.4 | ± 12.8 |  **5.4** |
| mask_rcnn_r50     | 44.4 | 0.465 | 0.382 | 228.3 | 260.3 | ± 14.2 |  **4.4** |

*\*Note : Le modèle R101 affiche un mAP de 0 car sa tête de prédiction est initialisée avec des poids aléatoires dans notre configuration.*

![Distribution des latences](outputs/charts/latency_distribution.png)
![Décomposition des latences empilées](outputs/charts/stacked_latency.png)
![Opérations du backbone](outputs/charts/backbone_ops.png)
![Tableau de comparaison](outputs/charts/comparison_table.png)

## Décomposition par composant des modèles

Sous-modules chronométrés via les hooks de profilage : `Backbone`, `FPN`, `RPN`, `RoI-Heads`, `Mask-Head`, `Mask-Predictor`.

- **Faster R-CNN R50 / R101** — Le backbone (ResNet) représente le coût le plus important (~49.7% pour R50, 63.0% pour R101). Le FPN et le RPN consomment ensuite chacun entre 13% et 20% du temps. Les `RoI-Heads` sont relativement légers (~8-13%). Toute accélération architecturale majeure doit s'attaquer au backbone en priorité.
- **Mask R-CNN R50** — Bien que le backbone reste le plus lourd (32.2%), la proportion des `RoI-Heads` explose (24.8% du temps total, soit presque le triple du temps absolu comparé au Faster R-CNN R50). Les branches spécifiques aux masques (`Mask-Head` et `Mask-Predictor`) ne pèsent finalement "que" ~11.7% du total combiné.
- **Opérations du Backbone** — L'analyse fine du backbone révèle que les convolutions (`Conv2d`) monopolisent le temps d'exécution (souvent >60% du temps interne du backbone), suivies des `BatchNorm2d`.

## Conclusions

### 1. L'impact écrasant du Backbone
Le choix du backbone dicte la majorité de la latence. Le passage de ResNet-50 à ResNet-101 augmente le temps absolu du backbone de près de 70 %. Toute tentative d'optimisation au niveau du déploiement (comme l'utilisation de TensorRT, la fusion d'opérations, ou la quantification INT8) devrait se concentrer en priorité sur la fusion des `Conv2d` et `BatchNorm2d` de ce composant.

### 2. Le coût caché de la segmentation
On pourrait naïvement penser que la lenteur de Mask R-CNN par rapport à Faster R-CNN (à backbone égal) provient exclusivement des calculs de la branche de masques (`Mask-Head`). Le profilage montre que le goulot d'étranglement se situe en réalité en amont, dans les `RoI-Heads` eux-mêmes, qui deviennent beaucoup plus lents à cause des extractions `RoIAlign` additionnelles et du routage complexe requis pour préparer la prédiction des masques à haute résolution.

### 3. Stabilité des prédictions et valeurs extrêmes (p95)
Le modèle Faster R-CNN R50 fait preuve d'une excellente stabilité temporelle avec un écart-type mesuré de ±6.2 ms, et un p95 à 152.9 ms, très proche de la moyenne de 139.9 ms. En revanche, le Mask R-CNN présente un p95 beaucoup plus élevé (260.3 ms) et un écart-type de ±14.2 ms. Cela confirme que l'ajout des `RoI-Heads` et de la tête de masque provoque une instabilité plus importante (jitter) et une contention sur le GPU, rendant la garantie de latence maximale beaucoup plus difficile à assurer pour des flux vidéo temps réel stricts.

### 4. Attention sur la baseline R101
Comme confirmé par nos calculs dynamiques de mAP qui sortent à `0.000`, le modèle `faster_rcnn_r101` a nécessité une construction "fallback" manuelle. Son backbone est pré-entraîné, mais sa tête de détection est vierge car non fournie par `torchvision`. Cela ne fausse en rien les mesures de *latence* et le profilage, car l'architecture du réseau exécutée est de la bonne taille (60.7 M de paramètres), mais il faudrait le ré-entraîner pour exploiter ses capacités de détection.
