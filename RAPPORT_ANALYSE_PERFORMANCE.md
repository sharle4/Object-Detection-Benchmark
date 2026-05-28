# Analyse de Performance Deep Learning : Architectures de Détection d'Objets

## 1. Protocole Expérimental

Cette étude comparative évalue trois architectures canoniques de détection d'objets : **Faster R-CNN R50**, la variante **Faster R-CNN R50 V2**, et **Mask R-CNN R50**. 

Les contraintes et méthodes de mesure sont les suivantes :
*   **Matériel** : NVIDIA Tesla T4.
*   **Données** : Sous-échantillon de validation COCO val2017.
*   **Charge de travail** : Batch size de 1.
*   **Mesure** : Isolation stricte de la latence GPU via `torch.cuda.Event` (synchronisation asynchrone) et exclusion du post-processing (`pycocotools`) pour éviter tout biais d'overhead CPU lors de la mesure de l'inférence.

---

## 2. Synthèse Globale : Précision vs Latence

L'évaluation met en évidence le compromis fondamental entre le pouvoir expressif du modèle (Précision mAP) et son coût computationnel (Latence).

| Modèle | mAP (COCO) | Latence P50 (ms) | Latence P90 (ms) | Latence P99 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **Faster R-CNN R50** | 0.1484 | 116.94 | 127.85 | 137.24 |
| **Faster R-CNN R50 V2 (R101)** | 0.1841 | 164.66 | 175.82 | 186.03 |
| **Mask R-CNN R50** | 0.1498 | 143.68 | 197.64 | 232.70 |

![Latency vs mAP](outputs/charts/latency_vs_map.png)

**Interprétation :**
1.  **Impact de l'architecture V2 (Lourd) :** Le passage à la variante V2 apporte un gain très significatif de **+24% en mAP** (0.148 $\rightarrow$ 0.184). Néanmoins, ce gain se paie au prix fort avec une dégradation de la latence médiane de **+40%** (+47 ms en P50).
2.  **Surcoût du Mask Head :** Par rapport au Faster R-CNN R50 classique, le Mask R-CNN maintient une précision `bbox` quasi-identique (0.1498), mais l'ajout de la branche de segmentation induit un surcoût direct de **+26.7 ms** sur la latence médiane. Fait notable : le P99 du Mask R-CNN s'envole (+95 ms par rapport au R50 classique), ce qui indique une variance d'exécution très forte (très probablement due à la variabilité du nombre de détections nécessitant une inférence de masque dans la RoI Head).

---

## 3. Profiling Macro-Architectural (Bilan par Sous-module)

L'analyse des temps d'exécution par composant (Backbone, FPN, RPN, RoI Head) révèle la distribution de la charge computationnelle.

| Composant | Faster R-CNN R50 | Faster R-CNN R50 V2 | Mask R-CNN R50 |
| :--- | :---: | :---: | :---: |
| **Backbone** | 59.67 ms (49.8%) | 56.06 ms (34.2%) | 54.58 ms (42.4%) |
| **FPN** | 20.29 ms (16.9%) | 20.89 ms (12.7%) | 20.60 ms (16.0%) |
| **RPN** | 23.42 ms (19.6%) | 40.43 ms (24.7%) | 24.48 ms (19.0%) |
| **RoI Head** | 16.45 ms (13.7%) | 46.47 ms (28.4%) | 28.98 ms (22.5%) |

**Analyse critique :**
*   **Domination du Backbone** : Historiquement, le réseau extracteur de caractéristiques (ResNet-50) consomme la part du lion, avoisinant les 55-60 ms sur ce GPU.
*   **Explosion de la RoI Head (Mask)** : Dans Mask R-CNN, le temps du RoI Head passe de 16.45 ms à 28.98 ms (+76%). C'est le prix exact de l'opération `RoIAlign` additionnelle et des convolutions de la Mask Branch.
*   **L'anomalie V2** : Sur la variante V2, le Backbone n'est pas plus lent (56 ms). L'explosion de latence (164 ms) provient intégralement du **RPN** (40.4 ms) et du **RoI Head** (46.5 ms). Cette architecture V2 emploie des têtes de détection plus lourdes ou un nombre d'ancres générées/proposées beaucoup plus important, saturant le calcul en aval.

---

## 4. Profiling Micro-Architectural & Hardware (L'Analyse Profonde)

### Analyse Intra-Backbone (Opérations PyTorch)
Les traces `torch.profiler` révèlent un profil d'exécution monolithique. Le Top 5 des opérations PyTorch est écrasé par une seule classe d'opérations :
1.  `aten::cudnn_convolution` : Représente entre **55% et 71%** du temps CUDA total.
2.  `aten::convolution` (Overhead Dispatch)
3.  `aten::_convolution`
4.  `aten::conv2d`

Les convolutions spatiales denses (3x3, 1x1) dictent la performance de bout en bout. Le poids des normalisations (BatchNorm) et des activations (ReLU) est rendu virtuellement marginal sur le temps CUDA brut (très peu de Self CUDA Time distinct dans les Top 10) par les heuristiques d'exécution de cuDNN et la domination absolue temporelle des calculs matriciels denses.

### Analyse Hardware (CUDA / T4)
Un profiling avec un "batch size de 1" induit un profil pathologique sur GPU :
*   **Overhead de Lancement (Python/CPU bound)** : L'extraction des traces PyTorch (`pt.trace.json`) révèle que le temps passé purement dans la fonction `cudaLaunchKernel` (Overhead du Driver) cumule **849 ms** pour Faster R-CNN R50, et explose à **1490 ms** pour Mask R-CNN sur la session profilée. Le CPU passe un temps considérable à préparer et soumettre les micro-kernels via le bus PCIe.
*   **Transferts Mémoire (H2D / D2H)** : Les transferts Host-to-Device (~83 ms) et Device-to-Host (de 1.7 ms à 69.8 ms pour Mask R-CNN) montrent que les allers-retours sont limités grâce à une bonne vectorisation, mais le Mask Head de Mask R-CNN exige un retour GPU->CPU nettement plus lourd (+68 ms).
*   **Taux d'utilisation SM** : Les convolutions sur des petites matrices (Batch Size de 1, résolution moyenne) ne permettent pas de saturer et nourrir simultanément les milliers de cœurs CUDA (SMs) de l'architecture Turing. Le temps de calcul brut (Compute) s'élève à 11.2s (R50) et 15.5s (V2/R101).

---

## 5. Diagnostic des Goulets d'Étranglement (Bottlenecks)

1.  **Pourquoi Mask R-CNN est lent ?** L'architecture est freinée par sa RoI Head (mask branch). Le temps de cette tête est presque doublé par rapport au Faster R-CNN standard (16.4 ms $\rightarrow$ 28.9 ms) causé par le traitement spatial lourd sur chaque `RoIAlign` pour prédire le masque binaire.
2.  **Pourquoi R101 (R50 V2) est-il sous-optimal sur ce hardware ?** Cette variante ne surcharge curieusement pas le Backbone (56ms) mais sature la bande passante avec un RPN (+72% de latence) et un RoI Head (+180% de latence) monstrueux. Sur un GPU T4 dont la bande passante mémoire est limitée (320 GB/s), ces têtes obèses et larges créent un fort ralentissement par excès de lectures/écritures.
3.  **Conclusion Hardware (Memory vs Compute bound)** : À un batch size de 1 sur T4, les architectures sont avant tout pénalisées par la **mémoire (Memory-bound)** et la **latence de lancement (CPU-bound)**. Les cœurs de calcul purs sont "starved" (affamés) et attendent les transferts mémoires inter-couches ou l'instruction suivante du CPU.

---

## 6. Pistes d'Optimisations (Stratégies Futures)

Basé sur les bottlenecks identifiés ci-dessus, voici les 4 leviers industriels recommandés pour diviser la latence :

1.  **Exportation TensorRT (Kernel Fusion)** :
    *   *Principe* : Compiler le modèle PyTorch en un engin TensorRT optimisé pour l'architecture Turing.
    *   *Impact* : Fusion verticale (Conv + Bias + ReLU) et horizontale des kernels. Cela réduit drastiquement les allers-retours avec la VRAM et élimine quasi intégralement le CPU Launch Overhead.
2.  **Quantification FP16 / INT8 (Post-Training Quantization)** :
    *   *Principe* : Utiliser les cœurs Tensor (Tensor Cores) natifs du T4, prévus pour les matrices de faible précision.
    *   *Impact* : Passage du poids de 32 bits à 16 ou 8 bits. Ceci divise par 2 à 4 la pression sur la bande passante mémoire, s'attaquant au bottleneck principal (Memory-bound) sans perte de mAP (en FP16) si bien calibré.
3.  **Intégration de CUDA Graphs** :
    *   *Principe* : Au vu du CPU Overhead identifié dans les logs profiler, capturer le graphe d'exécution PyTorch en une seule super-opération GPU pour les images de taille fixe.
    *   *Impact* : Soulage le processeur hôte (CPU) qui n'a plus à orchestrer les centaines d'opérations `aten::` à chaque passage, poussant l'exécution vers le Compute-bound réel.
4.  **Remplacement des routines NMS (Non-Maximum Suppression)** :
    *   *Principe* : Le filtrage des boîtes à la sortie du RPN et du RoI Head est une opération fondamentalement séquentielle qui casse le parallélisme.
    *   *Impact* : Remplacer l'implémentation standard par un plugin `BatchedNMS` hautement parallélisé en CUDA, empêchant la fragmentation mémoire en fin de modèle.
