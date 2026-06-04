# Méthodologie et Choix Architecturaux du Profiling

Ce document détaille les justifications théoriques et techniques derrière l'architecture de profilage développée. L'objectif est de garantir la validité scientifique des mesures de performance sur les architectures de détection d'objets en évitant les biais méthodologiques classiques.

---

## 1. Séparation Stricte : Latence vs Précision (mAP)

L'un des écueils majeurs lors du profilage matériel réside dans la tentative de mesurer la vitesse d'inférence en même temps que la précision.

> [!WARNING]  
> **D2H Sync Pollution** : Évaluer le mAP nécessite de transférer les boîtes englobantes et les scores générés par le modèle depuis la VRAM vers la RAM hôte (D2H - Device to Host). L'utilisation de méthodes comme `.cpu().numpy()` induit une synchronisation CUDA implicite et un délai de transfert PCI-Express. 

Si ce transfert est inclus dans la boucle de timing de la latence, la mesure finale ne reflète plus le temps de calcul du GPU, mais le goulot d'étranglement de la bande passante PCIe.

**Notre Solution** : Le pipeline est scindé en deux passes distinctes :
- **Phase 2a (Latence pure)** : Utilisation de `torch.cuda.Event`. Le CPU n'attend aucun résultat. Il se contente d'enqueue les kernels de manière asynchrone.
- **Phase 2b (mAP)** : L'objectif de cette passe est purement évaluatif via `pycocotools`. La latence matérielle est ignorée.

---

## 2. Délimitation des Sous-Modules : Le Biais de l'Effet Observateur

Pour comprendre *pourquoi* un modèle est lent, nous devons décomposer l'inférence en macro-modules (Backbone, FPN, RPN, RoI Heads). Cependant, la méthode de délimitation n'est pas triviale.

### L'Échec des Hooks Python Profonds

Une approche naïve consiste à enregistrer des `register_forward_hook` sur chaque convolution et activation PyTorch. Bien que séduisante, cette approche souffre du **Kernel Launch Overhead**. En Python, appeler le contexte d'un hook sur des centaines de sous-modules induit une latence côté CPU qui décale l'envoi des commandes au GPU. Le CPU n'arrive plus à alimenter le GPU assez vite, créant un artefact où le GPU attend (GPU starvation).

### La Supériorité de NVTX (NVIDIA Tools Extension)

Pour nos analyses matérielles (via Nsight), nous utilisons `torch.cuda.nvtx.range_push()` et `range_pop()`.

> [!TIP]  
> Les marqueurs NVTX sont injectés directement dans le flux d'exécution CUDA avec un surcoût quasi nul (~0.1µs). Ils permettent à l'analyseur matériel (Nsys) de regrouper les opérations sans bloquer le thread CPU Python.

Pour l'analyse logicielle (Top 5 des opérations), nous conjuguons cela avec `torch.profiler.record_function()` qui s'intègre nativement à l'écosystème PyTorch.

---

## 3. Analyse des Goulots d'Étranglement (Nsight Systems)

L'export du profil `nsys_report.nsys-rep` généré par `run_colab.sh` est notre source de données principale pour l'analyse des goulots d'étranglement. 

### Compute-Bound vs Memory-Bound
L'interface de Nsight Systems permet d'isoler les Kernels. Un kernel est généralement limité par l'un de ces deux facteurs :
1. **Compute-Bound** : Les unités arithmétiques et logiques (ALU, Tensor Cores) sont saturées. Ceci est typique des grandes convolutions `Conv2d` du ResNet (Backbone).
2. **Memory-Bound** : La vitesse est limitée par la bande passante mémoire (VRAM). Ceci est typique des couches de Batch Normalization, des activations (ReLU), et du RPN.

En exploitant les balises NVTX injectées dans `src/models.py`, il est possible d'isoler le sous-module `RoI_Heads` et de comprendre si son ralentissement provient du transfert mémoire induit par `RoIAlign` ou des calculs des couches fully-connected sous-jacentes.

---

## 4. Reproductibilité Stricte (Le Déterminisme des Données)

Le temps d'inférence d'un réseau *Two-Stage* (Faster/Mask R-CNN) est intrinsèquement lié aux données d'entrée. Une image complexe générera davantage de propositions dans le RPN, augmentant mécaniquement la charge de calcul du sous-module *RoI Heads*.

Pour garantir que les benchmarks soient comparables :
- La seed globale (`random`, `numpy`, `torch`) est fixée à `42`.
- Le flag `torch.backends.cudnn.deterministic = True` est activé, empêchant cuDNN de changer d'algorithme de convolution à la volée.
- Le `DataLoader` utilise la fonction `worker_init_fn` combinée à un `torch.Generator` figé. Ainsi, le sous-échantillon de 2000 images (`Subset`) sera toujours identique au fil des exécutions, produisant exactement la même complexité calculatoire pour les réseaux.