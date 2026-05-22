# Famille Torchvision Object Detection — conclusions

Source: `benchmark/benchmark.py`, résultats dans `outputs/results/summary.csv` et `outputs/results/latencies.csv`, graphiques dans `outputs/charts/`.

**Protocole:** Image représentative COCO 000000397133 (3x427x640), Colab T4 (14.6 GB), PyTorch 2.10.0+cu128, CUDA 12.8, batch 1, FP32. Latence = 50 itérations de chauffe + 1000 itérations chronométrées via `torch.cuda.Event`. Profilage additionnel via `torch.profiler` pour le détail des sous-modules et opérations du backbone. *(L'évaluation mAP n'est pas mesurée dans ce script de micro-benchmarking de latence, je me suis basé sur les score officiels).*

## TL;DR

- **Faster R-CNN R50 est le compromis le plus rapide** parmi les modèles testés (142.4 ms, 7.0 fps).
- Le passage d'un backbone **ResNet-50 à ResNet-101** entraîne une chute de performance notable (de 7.0 fps à 5.7 fps), avec un backbone qui accapare alors 63% du temps total.
- L'ajout de la **segmentation d'instance (Mask R-CNN)** sur un backbone R50 fait chuter le débit à 4.4 fps. Ce surcoût ne vient pas uniquement des têtes de masque, mais d'une augmentation importante du temps passé dans les `RoI-Heads`.
- La latence est **dominée par le backbone** (notamment les opérations `Conv2d`), faisant de ce composant la cible prioritaire pour toute optimisation (ex: TensorRT, quantification).

## Résultats (protocole)

| Modèle | mAP | Latence moyenne (ms) | Écart-type (ms) | FPS |
|---|---:|---:|---:|---:|
| faster_rcnn_r50   | — | 142.4 | ± 4.0 |  **7.0** |
| faster_rcnn_r101  | — | 176.8 | ± 16.7 |  **5.7** |
| mask_rcnn_r50     | — | 227.1 | ± 13.9 |  **4.4** |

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

### 3. Stabilité des prédictions (Jitter)
Le modèle Faster R-CNN R50 fait preuve d'une excellente stabilité temporelle (écart-type de seulement ±4.0 ms). En revanche, le R101 et le Mask R-CNN présentent des écarts-types beaucoup plus larges (±16.7 ms et ±13.9 ms respectivement). Cela suggère que ces modèles plus lourds provoquent une contention plus forte et irrégulière sur les ressources du GPU T4, rendant leur latence potentiellement problématique pour des applications temps réel strictes nécessitant une garantie de temps de réponse.

### 4. Attention sur la baseline R101
Le modèle `faster_rcnn_r101` a nécessité une construction "fallback" manuelle (backbone pré-entraîné, mais tête de détection initialisée aléatoirement) car il n'est pas fourni par défaut avec des poids COCO complets dans `torchvision`. Si cela ne fausse en rien les mesures de *latence* (l'architecture exécutée étant identique), ce modèle nécessiterait un réentraînement complet pour pouvoir comparer ses scores mAP aux autres modèles.
