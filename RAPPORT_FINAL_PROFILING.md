# Rapport Final de Profiling : Architectures de Détection d'Objets

Ce document agrège l'ensemble de l'analyse de performance (profiling macro et micro) effectuée sur trois architectures canoniques de détection d'objets, conformément aux exigences de l'étude. Il présente une évaluation fine des bottlenecks afin de justifier les futures optimisations.

---

## 1. Protocole Expérimental Commun

L'ensemble des expériences a été réalisé dans des conditions strictement identiques pour garantir une comparabilité absolue entre les modèles. Le pipeline méthodologique complet est illustré ci-dessous :

```mermaid
flowchart TD
    A[Phase 1: Warmup] -->|50 itérations| B[Phase 2: Latence & mAP]
    B -->|2000 images / torch.cuda.Event| C[Phase 3: Macro-Profiling]
    C -->|100 images / torch.profiler| D[Phase 4: Micro-Profiling]
    D -->|10 images / Nsight Systems| E((Optimisations Ciblées))
    
    classDef phase fill:#f9f,stroke:#333,stroke-width:2px;
    class A,B,C,D phase;
```

*   **Matériel (Hardware)** : NVIDIA Tesla T4 (Architecture Turing).
*   **Données** : Sous-échantillon fixe de validation `COCO val2017` (Batch size = 1).
*   **Précision Numérique** : Évaluation en format natif **FP32**, sans quantification ni précision mixte (AMP).
*   **Outils de Profiling** :
    *   `torch.profiler` et TensorBoard pour l'extraction macroscopique (sous-modules).
    *   `Nsight Systems` pour l'extraction microscopique (Hardware, Kernels CUDA, PCIe).

---

## 2. Modèles Testés et Versions

Les architectures proviennent de `torchvision.models.detection` (PyTorch). Pour éviter toute variation de performance liée aux poids par défaut dynamiques (DEFAULT), nous avons verrouillé les modèles sur des versions de poids explicites :

1.  **Faster R-CNN R50** : `fasterrcnn_resnet50_fpn` (`FasterRCNN_ResNet50_FPN_Weights.COCO_V1`)
2.  **Faster R-CNN R50 V2** : `fasterrcnn_resnet50_fpn_v2` (`FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1`) - Variante dotée de modules FPN et d'ancres modifiés.
3.  **Mask R-CNN R50** : `maskrcnn_resnet50_fpn` (`MaskRCNN_ResNet50_FPN_Weights.COCO_V1`)

---

## 3. Tableau Récapitulatif : Latence et Précision

> [!IMPORTANT]
> Ce tableau met en évidence le compromis Pareto entre le pouvoir expressif (mAP) et la latence (P50).

| Modèle | mAP (COCO) | Latence P50 (ms) | Latence P90 (ms) | Latence P99 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Faster R-CNN R50** | 0.1484 | 116.94 | 127.85 | 137.24 |
| **Faster R-CNN R50 V2** | 0.1841 | 164.66 | 175.82 | 186.03 |
| **Mask R-CNN R50** | 0.1498 | 143.68 | 197.64 | 232.70 |

---

## 4. Figures de Profiling et Décomposition par Sous-Module

La figure ci-dessous détaille la répartition du temps de calcul (en millisecondes) à travers les différents blocs fonctionnels de chaque architecture.

![Décomposition par sous-module](outputs/charts/submodules_bar_chart.png)

### Analyse des Bottlenecks par Architecture :
1.  **Faster R-CNN R50 (Baseline)** : Le Backbone ResNet-50 consomme environ la moitié du temps total (~60 ms). L'architecture est relativement équilibrée pour les têtes FPN, RPN et RoI.
2.  **Faster R-CNN R50 V2** : Malgré un Backbone quasi-identique (56 ms), la variante V2 subit une **explosion massive de la latence dans ses modules aval**. Le temps du RPN passe de 23 ms à 40 ms, et le temps de la RoI Head passe de 16 ms à 46 ms. Ce modèle génère des ancres plus lourdes, engorgeant le traitement sur GPU T4 au prix d'un mAP nettement supérieur.
3.  **Mask R-CNN R50** : Le surcoût exclusif de cette architecture par rapport au Faster R-CNN classique réside dans la **RoI Head** (qui inclut la prédiction de masques via l'ajout de `RoIAlign` et des convolutions de la *Mask Branch*). Son temps passe à près de 29 ms.

---

## 5. Analyse Micro-Architecturale du GPU (Vérité Matérielle Nsight Systems)

L'extraction des traces matérielles exactes via NVIDIA Nsight Systems (sur la variante `faster_rcnn_r50`) révèle une "vérité terrain" souvent masquée par les API haut-niveau de PyTorch. 

> [!NOTE]
> Il est normal de ne pas voir des opérations comme `conv2d` ou `add` dans les statistiques matérielles Nsight. Ces appels Python sont traduits par le driver NVIDIA en de microscopiques "Kernels" très optimisés pour la puce. 

**Dictionnaire de traduction matériel :**
| Appel PyTorch (CPU) | Kernel NVIDIA (GPU) | Interprétation |
| :--- | :--- | :--- |
| `aten::conv2d` (3x3) | `...winograd...` | Convolutions spatiales optimisées via l'algo Winograd. |
| `aten::conv2d` (1x1) / `Linear` | `...sgemm...` | Multiplications matricielles (Single Precision GEMM). |
| `aten::relu_`, `aten::add_` | `elementwise_kernel` | Opérations simples élément par élément (Kernel Fusion). |
| `torchvision::roi_align` | `roi_align_forward...` | Pooling spécifique pour l'extraction de régions R-CNN. |

La figure ci-dessous montre la répartition du "Compute GPU" (4957 ms au total) sur ces véritables kernels matériels :

![Répartition Kernels Nsight](outputs/charts/nsys_kernels_pie.png)

1.  **L'algorithme de Winograd (32.8% du temps GPU)** : Le kernel dominant est `_5x_cudnn_volta_scudnn_winograd...`. cuDNN détecte que le modèle ResNet est rempli de convolutions 3x3 et utilise l'algorithme mathématique de Winograd pour drastiquement réduire les opérations, prouvant une optimisation architecturale forte de base.
2.  **L'écrasante preuve du FP32 (25% du temps GPU)** : Le deuxième groupe de kernels est composé de `volta_sgemm_128x64...`. L'acronyme **SGEMM** signifie *Single Precision General Matrix Multiply*. Cela prouve irréfutablement que les convolutions 1x1 s'exécutent en FP32 natif, sans **aucun usage des Tensor Cores** du GPU T4 !
3.  **Opérations résiduelles rapides** : Les kernels `elementwise` (11.8%) confirment la légèreté matérielle des connexions résiduelles (Additions) et des activations ReLU du ResNet grâce à la fusion de kernels.

---

## 6. L'Envers du Décor : CPU Overhead et Transferts Mémoire

Le chronométrage GPU seul masque d'énormes goulots d'étranglement matériels lors d'un déploiement à Batch Size 1. Voici le pipeline d'exécution chronologique (Cycle de Vie) d'une inférence :

![Cycle de vie Inférence](outputs/charts/inference_lifecycle_bar.png)

### Explication du Pipeline et des Limites

1.  **Étape 1 : CPU Launch Overhead (Python $\rightarrow$ Driver)**
    *   *Le temps pris* : Très élevé (plusieurs ms par image). Le GPU passe son temps à attendre.
    *   *Pourquoi ?* PyTorch est dynamique. Le CPU Python doit "préparer" et envoyer des milliers de petites requêtes (`cudaLaunchKernel`) au GPU via le bus PCIe.
    *   *Comment le réduire ?* En utilisant **CUDA Graphs** ou **NVIDIA TensorRT** pour capturer le graphe entier et l'envoyer en une seule requête, éliminant ce "bavardage" CPU.
2.  **Étape 2 & 4 : Transferts Mémoire (Bus PCIe)**
    *   *Le temps pris* : Asymétrie totale. Le transfert Host-to-Device (H2D) écrase le transfert Device-to-Host (D2H).
    *   ![Répartition Mémoire Nsight](outputs/charts/nsys_memory_pie.png)
    *   *Pourquoi ?* Envoyer une image HD (1333x800) de la RAM au GPU (H2D) pèse lourd sur la bande passante PCIe (93.2% du temps d'attente mémoire). À l'inverse, ramener quelques coordonnées de Bounding Boxes (D2H) est instantané (4.8%).
    *   *Comment le réduire ?* Utiliser de la mémoire paginée épinglée (**Pinned Memory** via `pin_memory=True`) pour accélérer le DMA H2D.
3.  **Étape 3 : Calcul GPU (Compute)**
    *   *Pourquoi est-il lent ?* Parce que les matrices (Poids et Activations) sont manipulées en pleine précision (FP32), saturant les unités de calcul standards du T4 (cf. les Kernels SGEMM).
    *   *Comment le réduire ?* Passer à la quantification **INT8**. Les tenseurs seront 4x plus petits (soulageant la mémoire) et les calculs s'exécuteront sur les ultra-rapides Tensor Cores matériels.

---

## 7. Justification des Choix d'Optimisation (Conclusion)

Ce diagnostic complet permet de cibler scientifiquement les futures optimisations :

1.  **Vaincre le CPU Launch Overhead (Bottleneck principal)** : 
    *   *Pourquoi ce choix ?* Les modèles sont bridés par le CPU. Python est trop lent pour orchestrer et envoyer les milliers de micro-opérations au GPU en temps réel.
    *   *Optimisation proposée* : Intégration de **CUDA Graphs** ou exportation du modèle vers **NVIDIA TensorRT**.
    *   *Influence attendue* : Ces technologies "capturent" le graphe d'exécution et fusionnent les opérations. Cela élimine les allers-retours constants sur le bus PCIe entre le CPU et le GPU, permettant au T4 d'enchaîner les calculs sans temps mort.
2.  **Optimiser le Compute GPU (RoI / RPN saturés sur la V2)** : 
    *   *Pourquoi ce choix ?* Les calculs lourds (convolutions) sont tous réalisés en FP32, saturant la bande passante et la puissance brute du GPU.
    *   *Optimisation proposée* : **Quantification en FP16 ou INT8** (Post-Training Quantization).
    *   *Influence attendue* : Diviser par 2 ou 4 la taille des tenseurs réduit de moitié la pression sur la mémoire (Memory-Bound). Surtout, cela débloque l'utilisation des coeurs spécialisés **Tensor Cores** du GPU T4, capables de démultiplier le débit des convolutions matricielles avec une perte de mAP négligeable.
