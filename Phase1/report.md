### Rapport d'Analyse des Performances et Goulots d'Étranglement à l'Inférence

#### 1. Problématique et Protocole Expérimental

L'objectif de cette étude est de cartographier l'exécution matérielle et logicielle de modèles de détection d'objets sur le jeu de données COCO. Le protocole d'évaluation est strictement défini pour refléter des contraintes de déploiement temps réel strictes :

* **Taille de lot (Batch Size) :** 1. Ce choix empêche le lissage des temps de calcul et met en évidence la latence pure ainsi que le coût de lancement des noyaux (CPU-bound overhead).
* **Précision matérielle :** FP32 (virgule flottante 32 bits). Ce format sert de base de référence (baseline) pour identifier les limites architecturales avant toute dégradation volontaire via la quantification (FP16/INT8).
* **Métriques cibles :** Latence (ms), FPS, Mean Average Precision (mAP) globale, et temps d'exécution isolé des opérateurs élémentaires du backend C++/CUDA.

#### 2. Présentation des Familles de Modèles

* **RetinaNet (2017)**
* **Objectif et Promesse :** Atteindre la précision des modèles à deux étages (comme Faster R-CNN) avec la vitesse des modèles à un étage (SOTA de l'époque).
* **Innovation :** Introduction de la *Focal Loss* pour atténuer mathématiquement l'influence du fond (background) et forcer le réseau à apprendre sur les exemples difficiles [Lin et al., 2017].
* **Architecture :** Réseau convolutif (CNN) *One-Stage* couplé à une pyramide de caractéristiques (FPN) utilisant des boîtes d'ancrage (*Anchor-based*).


* **FCOS (2019)**
* **Objectif et Promesse :** Simplifier la détection en éliminant le réglage fastidieux des hyperparamètres liés aux ancres, tout en maintenant les performances temps réel.
* **Innovation :** Architecture *Anchor-free* effectuant des prédictions directes par pixel, couplée à une métrique de *Center-ness* pour filtrer les détections de faible qualité [Tian et al., 2019].
* **Architecture :** Réseau CNN *One-Stage* entièrement convolutionnel (FCN).


* **EfficientDet (2020)**
* **Objectif et Promesse :** Fournir une famille de modèles hautement scalables, capables de s'adapter aux contraintes matérielles allant du mobile aux serveurs.
* **Innovation :** *Compound Scaling* (redimensionnement heuristique de la résolution, profondeur et largeur) et réseau *BiFPN* (fusion bidirectionnelle des caractéristiques) [Tan et al., 2020].
* **Architecture :** Réseau CNN *One-Stage* exploitant massivement les blocs MBConv (convolutions séparables).



#### 3. Briques Élémentaires et Opérateurs

L'analyse de l'inférence requiert de descendre au niveau des appels noyaux.

**A. Convolution 2D Standard (`Conv2d`)**

* **Mathématiques :** $y_{i,j} = \sum_{m,n} w_{m,n} \cdot x_{i+m, j+n} + b$
* **Rôle :** Extraction dense de caractéristiques spatiales.
* **Coût et Accélération :** Opération à très haute intensité arithmétique (*Compute-bound*). Elle est très facile à accélérer en FP16 grâce aux *Tensor Cores* des GPU NVIDIA via cuDNN, à condition que les dimensions des canaux soient des multiples de 8 ou 32.

**B. Convolution Séparable en Profondeur (`Depthwise Conv2d`)**

* **Rôle :** Alléger le réseau en appliquant un filtre spatial unique par canal d'entrée.
* **Coût et Accélération :** Difficile à accélérer sur GPU standard à Batch Size = 1. La très faible charge de calcul arithmétique rend l'opération *Memory-bound* (limitée par la bande passante) et engendre une fragmentation matérielle sévère.

**C. Normalisation (`FrozenBatchNorm2d`)**

* **Mathématiques :** $y = \gamma \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$
* **Rôle :** Stabilisation du gradient à l'entraînement.
* **Coût et Accélération :** À l'inférence, $\mu$ et $\sigma$ sont constants. L'opération n'est qu'une double lecture/écriture en mémoire pour une simple transformation affine. Elle est triviale à accélérer en la supprimant via fusion mathématique.

**D. Activation Non-Linéaire (`SiLU` / Swish)**

* **Mathématiques :** $y = x \cdot \frac{1}{1 + e^{-x}}$
* **Rôle :** Introduire la non-linéarité (utilisée dans EfficientDet pour ses gradients lisses).
* **Coût et Accélération :** Coût mémoire exorbitant si non fusionnée. Facile à accélérer par *Kernel Fusion* (calcul conjoint avec la convolution précédente dans les registres du GPU).

#### 4. Synthèse des Performances Globales

| Modèle | Latence (ms) | FPS | mAP (0.50:0.95) | mAP (0.50) |
| --- | --- | --- | --- | --- |
| EfficientDet_D4 | 133.24 | 7.5 | 0.4804 | 0.6661 |
| FCOS_R50 | 140.14 | 7.1 | 0.4004 | 0.5935 |
| RetinaNet_R50 | 149.58 | 6.7 | 0.3704 | 0.5657 |
| RetinaNet_R101 | 151.59 | 6.6 | 0.4221 | 0.6254 |
| EfficientDet_D5 | 288.95 | 3.5 | 0.4951 | 0.6880 |
| EfficientDet_D6 | 391.61 | 2.6 | 0.5034 | 0.6973 |

#### 5. Résultats du Profilage Opérationnel

**Répartition moyenne du temps par type d'opération (%)**

| Modèle | Convolution | Normalisation | Activation | Autre (Mémoire, Synchro, etc.) |
| --- | --- | --- | --- | --- |
| EfficientDet_D4 | 70.40 | 6.17 | 16.15 | 7.29 |
| EfficientDet_D5 | 76.04 | 3.55 | 15.04 | 5.37 |
| EfficientDet_D6 | 77.49 | 3.67 | 13.50 | 5.34 |
| FCOS_R50 | 75.93 | 16.15 | 6.72 | 1.20 |
| RetinaNet_R50 | 80.74 | 12.01 | 6.09 | 1.16 |

**RetinaNet_R50**
aten::conv2d (113.13), aten::add (8.60), aten::add_ (8.45), aten::mul (8.45), aten::relu_ (8.31), aten::clamp_min_ (8.31), aten::reshape (2.87), aten::copy_ (1.71), aten::clone (1.45), aten::nonzero (1.31)

**FCOS_R50**
aten::conv2d (97.02), aten::add (8.57), aten::mul (8.36), aten::add_ (7.90), aten::clamp_min_ (6.85), aten::relu_ (6.85), aten::group_norm (3.72), aten::reshape (2.22), aten::empty (1.91), aten::relu (1.54)

**EfficientDet_D4**
aten::conv2d (52.30), aten::batch_norm (16.68), aten::silu_ (13.38), aten::cat (8.77), aten::stack (8.15), aten::mul (7.86), aten::pad (5.44), aten::constant_pad_nd (5.44), aten::sum (4.77), aten::copy_ (4.71)

**RetinaNet_R50**
[Conv2d] cls_logits (102.90), [Conv2d] regression_head.conv.0 (35.76), [Conv2d] classification_head.conv.3 (32.76), [FrozenBatchNorm2d] layer1.0.bn3 (6.91)

**FCOS_R50**
[Conv2d] classification_head.conv.9 (32.10), [Conv2d] regression_head.conv.0 (32.09), [FrozenBatchNorm2d] layer1.2.bn3 (6.92)

**EfficientDet_D4**
[Conv2dSame] blocks.1.0.conv_dw (17.43), [Conv2d] predict.conv_pw (14.50), [SiLU] blocks.1.0.bn1.act (7.65)

---

#### 6. Analyse Approfondie des Goulots d'Étranglement (Bottlenecks)

L'interprétation des traces met en lumière cinq goulots majeurs limitant les performances en production.

**A. La Normalisation Non Fusionnée (Conv-BN Folding)**

* **Constat :** Les couches `FrozenBatchNorm2d` consomment entre 12 % et 16 % du temps total sur FCOS et RetinaNet.
* **Cause matérielle :** Le tenseur est écrit en mémoire VRAM après la convolution, puis relu intégralement pour appliquer les coefficients $\gamma$ et $\beta$, avant d'être réécrit. C'est un pur goulot de bande passante (*Memory-bound*).
* **Résolution :** L'opération mathématique étant purement linéaire en inférence, les constantes de la Batch Norm doivent être pré-calculées et absorbées dans les poids ($w$) et les biais ($b$) de la convolution.
* **Support Backend :** La fonction `torch.nn.utils.fusion.fuse_conv_bn_eval` résout ce problème nativement en PyTorch. TensorRT et ONNX Runtime l'appliquent systématiquement par défaut lors de la compilation du graphe.

**B. Le Mur Mémoire des Activations (SiLU)**

* **Constat :** L'activation SiLU représente plus de 16 % du temps d'exécution sur EfficientDet (traduite par `aten::silu_`).
* **Cause matérielle :** Bien qu'effectuée en "in-place", l'opération requiert un balayage complet de la mémoire pour exécuter le calcul $x \cdot \sigma(x)$. À Batch Size 1, la capacité de calcul des cœurs CUDA est inexploitée au profit des bus mémoires.
* **Résolution :** La *Kernel Fusion*. L'objectif est de générer un noyau C++ sur mesure qui applique l'activation à la volée directement dans le registre (SRAM) du GPU immédiatement après le calcul de la convolution, économisant un aller-retour en VRAM.
* **Support Backend :** Le compilateur JIT de PyTorch (`torch.compile` avec TorchInductor) ou les algorithmes de fusion avancés de TensorRT.

**C. Fragmentation et Overhead d'Ordonnancement (CPU-Bound)**

* **Constat :** Les appels massifs aux convolutions séparables (`aten::_conv_depthwise2d` et `Conv2dSame`) d'EfficientDet fragmentent l'exécution.
* **Cause matérielle :** À Batch Size 1, la résolution spatiale des couches profondes est si faible (ex: 16x16) que l'exécution mathématique de la *Depthwise* sur le GPU dure moins d'une microseconde. L'API logicielle `cudaLaunchKernel`, exécutée par le CPU pour envoyer l'ordre, requiert environ 3 à 5 microsecondes. Le processeur sature, et le GPU attend à vide.
* **Résolution :** Capturer la séquence d'instructions complète et l'envoyer au GPU en une seule passe.
* **Support Backend :** CUDA Graphs (via `torch.cuda.make_graphed_callables`) ou l'exportation vers un moteur unifié comme TensorRT.

**D. Synchronisations Bloquantes et Post-Processing Asymétrique**

* **Constat :** RetinaNet souffre de latences induites par des opérations telles que `cudaStreamSynchronize`.
* **Cause matérielle :** L'approche *Anchor-based* génère des milliers de boîtes physiques. PyTorch effectue des opérations de tri et de filtrage (NMS) qui nécessitent des conditions logiques (if/else). Le CPU force le GPU à se synchroniser pour lire les scores de prédiction avant de continuer, brisant le pipeline d'exécution asynchrone.
* **Résolution :** Déporter intégralement le calcul du NMS et le tri (Top-K) au sein du GPU via des noyaux vectorisés spécialisés.
* **Support Backend :** L'utilisation du `BatchedNMSPlugin` ou `EfficientNMS` natifs de TensorRT permet d'éliminer totalement le recours au CPU durant le post-processing.

**E. Copies Cachées liées à la Contiguïté Mémoire**

* **Constat :** L'apparition récurrente de `aten::as_strided` suivi de `aten::clone` dans l'agrégation des pyramides de caractéristiques (FPN).
* **Cause matérielle :** PyTorch manipule les tenseurs via des vues virtuelles (changement de *stride*). Cependant, les routines optimisées de NVIDIA (cuDNN) exigent des blocs mémoires contigus. Une allocation dynamique et une copie mémoire sont donc déclenchées furtivement en arrière-plan.
* **Résolution :** Compiler le modèle en forçant le format mémoire *Channels Last* (NHWC), qui est le format optimisé pour les cœurs Tensor.
* **Support Backend :** `model.to(memory_format=torch.channels_last)` en PyTorch natif, optimisé ensuite par TensorRT.

#### 7. Optimisations implémentées:

**1. Famille RetinaNet**

* **Optimisation 1 : Fusion Conv-BN (`torch.nn.utils.fusion.fuse_conv_bn_eval`)**
* **Goulot ciblé :** Les multiples accès mémoire générés par les couches `FrozenBatchNorm2d` (représentant ~12 % de la latence).
* **Justification :** L'implémentation est triviale (une seule ligne de code) et supprime physiquement les nœuds de normalisation du graphe d'inférence.


* **Optimisation 2 : Précision Mixte Automatique (PyTorch AMP / FP16)**
* **Goulot ciblé :** Le coût arithmétique massif des convolutions 2D standards (`Conv2d`, ~80 % du temps).
* **Justification :** L'utilisation du gestionnaire de contexte `torch.autocast` permet d'exploiter les cœurs Tensor (Tensor Cores) du GPU sans réécrire la logique complexe du générateur d'ancres et du NMS.



**2. Famille FCOS**

* **Optimisation 1 : Fusion Conv-BN**
* **Goulot ciblé :** Les couches de normalisation qui accaparent plus de 16 % du temps total d'exécution.
* **Justification :** Comme pour RetinaNet, le gain est immédiat et réduit l'empreinte mémoire maximale.


* **Optimisation 2 : Compilation de Graphe (`torch.compile`)**
* **Goulot ciblé :** Le coût mémoire des autres briques *element-wise* non fusionnables mathématiquement (comme `GroupNorm` et les activations `ReLU`).
* **Justification :** Le backend TorchInductor va générer du code Triton personnalisé pour fusionner ces opérations directement dans les noyaux de convolution, limitant les allers-retours avec la VRAM.



**3. Famille EfficientDet**

* **Optimisation 1 : Compilation de Graphe (`torch.compile`)**
* **Goulot ciblé :** La saturation de la bande passante mémoire provoquée par l'activation complexe `SiLU` (16 % du temps).
* **Justification :** La compilation permet une fusion de noyaux (*Kernel Fusion*) : l'opération $x \cdot \sigma(x)$ sera calculée directement dans les registres ultra-rapides du GPU immédiatement après la convolution.


* **Optimisation 2 : PyTorch CUDA Graphs**
* **Goulot ciblé :** L'overhead du CPU (`cudaLaunchKernel`) et la fragmentation causés par la multitude de convolutions séparables (`aten::_conv_depthwise2d`) à un Batch Size de 1.
* **Justification :** CUDA Graphs capture la séquence entière des micro-noyaux et les lance en une seule commande asynchrone, ce qui résout le problème de sous-occupation du GPU causé par la lenteur de l'ordonnancement du CPU.

#### 8. Résultats obtenus.

Voici le tableau mis en forme :

| Modèle | Backend | Précision | Optimisation | Latence (ms) | FPS | mAP (0.50:0.95) | Remarques |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RetinaNet_R50 | PyTorch eager | FP32 | Baseline (Aucune) | 149.58 | 6.70 | 0.3704 | Référence initiale. |
| RetinaNet_R50 | PyTorch | FP16 | AMP | 71.97 | 13.89 | 0.3701 | Latence divisée par 2. mAP préservée. Tensor Cores activés. |
| FCOS_R50 | PyTorch eager | FP32 | Baseline (Aucune) | 140.14 | 7.10 | 0.4004 | Référence initiale. |
| FCOS_R50 | PyTorch | FP16 | AMP | 69.56 | 14.38 | 0.3217 | Effondrement de la mAP. Problème de stabilité FP16. |
| EfficientDet_D4 | PyTorch eager | FP32 | Baseline (Aucune) | 133.24 | 7.50 | 0.4804 | Référence initiale. |
| EfficientDet_D4 | TorchInductor | FP32 | torch.compile | 83.91 | 11.92 | 0.4804 | Latence réduite de 37 %. mAP intacte. Kernel Fusion réussi. |