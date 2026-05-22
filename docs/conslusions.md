# Bases de référence (Baselines) en Détection d'Objets — Conclusions

**Protocole :** Colab Tesla T4, batch 1, FP32, sans compilation/quantification. Latence = 5 itérations de chauffe (warmup) + 30 itérations chronométrées via `torch.cuda.Event` sous `torch.no_grad()` / `inference_mode()`. Les sous-modules sont chronométrés via des *forward hooks*.

## En Bref (TL;DR)

- **FCOS-R50 est le modèle le plus rapide** évalué ici (124,8 ms / 8,0 FPS), devançant légèrement RetinaNet-R50.
- **EfficientDet échange la complexité des Têtes de détection (Heads) contre celle du FPN.** Alors que RetinaNet passe ~45% de son temps d'inférence dans ses têtes de prédictions très lourdes, EfficientDet passe ~30% du sien dans son énorme BiFPN, mais résout les têtes quasi instantanément.
- **La montée en échelle (scaling) coûte cher :** Passer de RetinaNet-R50 à R101 multiplie presque par trois le temps d'inférence (134 ms → 377 ms). EfficientDet passe à l'échelle de façon strictement linéaire de D4 à D6 (135 ms → 295 ms → 404 ms).
- **Empreinte mémoire :** Les modèles Torchvision natifs (RetinaNet/FCOS) sont extrêmement efficaces en mémoire avec un batch de 1 (~550–600 Mo). La librairie `effdet` conserve plus de buffers, tirant ~1,1 à 1,3 Go pour la série D.

## Résultats (Protocole)

| Modèle | Latence moyenne (ms) | Écart-type (ms) | FPS | Pic Mémoire GPU (Mo) |
|---|---:|---:|---:|---:|
| **FCOS_R50** | **124.8** | ± 12.3 | **8.0** | 595.6 |
| **RetinaNet_R50** | 134.8 | ± 13.0 | 7.4 | **550.9** |
| **EfficientDet_D4** | 135.1 | **± 0.6** | 7.4 | 1071.7 |
| **EfficientDet_D5** | 295.8 | ± 3.7 | 3.4 | 1077.9 |
| **RetinaNet_R101**| 377.3 | ± 39.5 | 2.7 | 1071.7 |
| **EfficientDet_D6** | 404.0 | ± 2.1 | 2.5 | 1338.2 |

## Décomposition par Composant (Sous-modules)

Les sous-modules ont été chronométrés via des *forward hooks*. Les différents paradigmes d'architectures révèlent des goulots d'étranglement (bottlenecks) très différents.

### 1. RetinaNet vs. FCOS (Basé sur les ancres vs. Sans ancres)
Tous deux utilisent un *backbone* ResNet-50 et un FPN standard, mais génèrent les prédictions différemment.
- **FCOS-R50 (125 ms) :** Le backbone prend ~49% du temps (61 ms). La tête de classification est beaucoup plus rapide que celle de RetinaNet (23,6 ms vs 37,0 ms), ce qui explique l'avance globale de FCOS. Le FPN est extrêmement léger (~7,6 ms).
- **RetinaNet-R50 (135 ms) :** Le backbone prend ~41% (55 ms). Parce qu'il s'appuie sur un maillage dense d'ancres, sa tête de classification est très lourde (37 ms, soit >25% du temps total). 

### 2. Le Paradigme EfficientDet
EfficientDet utilise un backbone EfficientNet + un réseau de fusion BiFPN.
- **EfficientDet-D4 (135 ms) :** Égale RetinaNet-R50 globalement, mais y parvient de manière totalement différente. Le backbone prend 52% (70 ms). Le **BiFPN est massif**, occupant 30% du temps total (41 ms) contre seulement 9 ms pour le FPN standard de RetinaNet. En revanche, les têtes sont hautement optimisées et ne prennent que ~16 ms au total (contre ~60 ms pour RetinaNet).
- **EfficientDet-D6 (404 ms) :** Les proportions restent exactement les mêmes avec l'augmentation drastique de la résolution. Backbone (219 ms, 54%), BiFPN (110 ms, 27%), Têtes (62 ms, 15%). 

### 3. Mise à l'échelle (RetinaNet R50 vs R101)
Passer d'un ResNet-50 à un ResNet-101 dans RetinaNet s'avère étonnamment inefficace sous ce protocole d'inférence :
- La latence du backbone double logiquement (55 ms → 111 ms).
- De façon inattendue, **la latence de la tête de classification explose complètement** (37 ms → 149 ms). Cela indique que la dynamique différente des canaux du R101 crée un goulot d'étranglement sévère dans les noyaux de convolution des têtes d'ancres, rendant la version R101 lente de façon disproportionnée.

## Découvertes & Implications

### 1. L'Artéfact de Stabilité (NMS)
Observez l'écart-type (`std_ms`) dans les résultats. Les modèles Torchvision (RetinaNet, FCOS) ont une variance élevée (± 12-40 ms), tandis que les modèles `effdet` sont extrêmement stables (± 0,6-3,7 ms). 
Cela s'explique très probablement par le fait qu'`effdet` gère la NMS (Non-Maximum Suppression) entièrement à l'intérieur d'une architecture statique/tracée (`bench_task`), tandis que Torchvision résout dynamiquement les dimensions pour la NMS sur chaque image via un *dispatch* Python/C++, causant des pics de latence côté CPU en fonction du nombre de propositions de boîtes (bounding boxes) détectées par le modèle.

### 2. Où optimiser ? (Cibles de Pareto)
- Si l'on doit optimiser **RetinaNet**, il faut se concentrer strictement sur la `classification_head`. La compiler (via TensorRT ou `torch.compile()`) ou réduire drastiquement le nombre d'ancres apportera des gains massifs.
- Si l'on doit optimiser **EfficientDet**, le goulot d'étranglement est la fusion de caractéristiques du `BiFPN`. Les têtes, quant à elles, sont déjà proches du plancher d'exécution matériel.

### 3. Conclusion pour le Déploiement
- **FCOS-R50** est actuellement la base de référence la plus sûre et la plus équilibrée pour un déploiement sur GPU T4 (le plus rapide, faible empreinte mémoire, simplicité du modèle sans ancres).
- **EfficientDet-D4** est une alternative solide si l'environnement de déploiement est limité par le calcul des têtes de détection, car cette architecture déplace habilement la charge mathématique vers les couches BiFPN (plus facilement optimisables par les compilateurs matériels).