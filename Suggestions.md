## EfficientNet D4
### 1. Fusion algébrique toutes les batch normalisations avec les convolutions qui les précèdent. 
  ```
  (conv_dw): Conv2d(24, 24, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), groups=24, bias=False)
            (bn1): BatchNormAct2d(
              24, eps=0.001, momentum=0.1, affine=True, track_running_stats=True
              (drop): Identity()
              (act): SiLU(inplace=True)
            )
  ``` 
  deviendrait une BNCONV (On applique une trasnformation ) + siLU

  **Resultat attendu**: En modifiant les poids uniquement de la conv, on passerait à une conv biaisée qui s'executera en avec un temps quasiment inchangé, et on economiserait le temps utilisé pour la batch_norm 

  **Formules mathématiques**: 
  En mode inférence (`model.eval()`), la couche `BatchNorm2d` cesse de calculer les statistiques sur le batch en cours. Elle utilise les moyennes et variances globales accumulées à l'entraînement (`running_mean` $\mu$ et `running_var` $\sigma^2$). L'opération se réduit à une équation déterministe :

  $$y=\gamma\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta$$

  Cette équation peut être réécrite sous la forme d'une simple transformation affine ($y=ax+b$) pour chaque canal :

  $$y=\left(\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}\right)x+\left(\beta-\frac{\gamma\mu}{\sqrt{\sigma^2+\epsilon}}\right)$$


  **La vraie optimisation (Conv-BN Fusion) :**
  Dans une architecture CNN typique, ce bloc `BatchNormAct2d` est toujours précédé d'une couche de convolution (`nn.Conv2d`). L'optimisation consiste à absorber la transformation affine du BatchNorm directement dans les poids ($W$) et le biais ($B$) de la convolution :

  $$W_{new}=W_{conv}\cdot\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}$$

  $$B_{new}=\left(B_{conv}-\mu\right)\cdot\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}+\beta$$

  