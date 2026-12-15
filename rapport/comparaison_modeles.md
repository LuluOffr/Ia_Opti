# Tableau de comparaison des modèles

Tableau 1 — Résultats sur le test officiel (715 pièces : 453 défectueuses, 262 bonnes). Seuil réglé sur la validation (rappel visé 99,5 %), facteur de doute 2. « Défauts acceptés » = pièces défectueuses qui partiraient chez le client (l'erreur la plus grave).

| Modèle | Architecture | Images entraînement | Seed | Seed tirage | Appareil entraînement | Durée entraînement (min) | Seuil | Accuracy (seuil 0,5) | AUC | Défauts acceptés | Bonnes pièces rejetées | Défauts acceptés (tri 3 issues) | % contrôle humain | Débit (pièces/s) | Taille (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mobilenetv2_20261124_105704 | MobileNetV2 | 800 | 42 | 42 | CPU | 2,9 | 0,174 | 0,9818 | 0,9979 | 2 | 46 | 1 | 6,7 | 61,8 | 10,9 |
| mobilenetv2_20261215_001041 | MobileNetV2 | 5638 | 42 | — | CPU | 13 | 0,32 | 0,9958 | 0,9998 | 3 | 2 | 1 | 1 | 62,8 | 10,9 |
| patchcore_20261214_141543 | PatchCore | 400 | 42 | 42 | CPU | 20,2 | 0,056 | 0,9455 | 0,9863 | 1 | 70 | 0 | 9,1 | 7,8 | 12,6 |
| patchcore_20261214_135246 | PatchCore | 400 | 42 | 42 | GPU | 2,2 | 0,056 | 0,9455 | 0,9863 | 1 | 70 | 0 | 9,1 | 33,6 | 12,6 |
| resnet50_20261214_131456 | ResNet50 | 800 | 1 | 1 | CPU | 7,6 | 0,12 | 0,986 | 0,9989 | 1 | 39 | 1 | 5,2 | 20,9 | 97,1 |
| resnet50_20261214_132700 | ResNet50 | 800 | 2 | 2 | CPU | 7,5 | 0,215 | 0,9832 | 0,9982 | 2 | 34 | 2 | 4,8 | 20,7 | 97,1 |
| resnet50_20261214_133935 | ResNet50 | 800 | 3 | 3 | CPU | 8,4 | 0,126 | 0,9874 | 0,998 | 2 | 37 | 2 | 5,3 | 22,2 | 97,1 |
| resnet50_20261124_105318 | ResNet50 | 800 | 42 | 42 | CPU | 7 | 0,139 | 0,993 | 0,9986 | 2 | 21 | 2 | 3,6 | 23 | 97,1 |
| resnet50_20261215_003927 | ResNet50 | 5638 | 42 | — | CPU | 27,6 | 0,359 | 0,9916 | 0,9996 | 2 | 4 | 1 | 1,1 | 24,8 | 97,1 |
| vgg16_20261124_102521 | VGG16 | 800 | 42 | 42 | CPU | 14,9 | 0,108 | 0,9776 | 0,9973 | 2 | 40 | 1 | 5,6 | 16,6 | 59,5 |
| vgg16_20261215_015930 | VGG16 | 5638 | 42 | — | CPU | 64,6 | 0,096 | 0,9874 | 0,9983 | 3 | 17 | 3 | 1,5 | 12,6 | 59,5 |
| yolo11n-cls_20261214_131543 | YOLO11n-cls | 800 | 1 | 1 | GPU | 2 | 0,04 | 0,9958 | 0,9999 | 0 | 9 | 0 | 2,5 | 234,3 | 3,2 |
| yolo11n-cls_20261214_132745 | YOLO11n-cls | 800 | 2 | 2 | GPU | 1,7 | 0,003 | 0,9958 | 0,9998 | 0 | 79 | 0 | 8,8 | 291,9 | 3,2 |
| yolo11n-cls_20261214_134015 | YOLO11n-cls | 800 | 3 | 3 | GPU | 1,5 | 0,001 | 0,9916 | 0,9994 | 0 | 80 | 0 | 8 | 285,6 | 3,2 |
| yolo11n-cls_20261124_105740 | YOLO11n-cls | 800 | 42 | 42 | GPU | 1,5 | 0,004 | 0,9958 | 0,9989 | 1 | 35 | 1 | 5,3 | 388,1 | 3,2 |
| yolo11n-cls_20261124_102612 | YOLO11n-cls | 800 | 42 | 42 | CPU | 3 | 0,002 | 0,993 | 0,9988 | 1 | 44 | 1 | 5,9 | 202,4 | 3,2 |
| yolo11n-cls_20261214_235045 | YOLO11n-cls | 5638 | 42 | — | GPU | 6,1 | 0,555 | 0,9986 | 1 | 1 | 0 | 0 | 0,1 | 95,1 | 3,2 |

Tableau 2 — Moyenne ± écart-type par architecture (mêmes réglages, seeds différentes : tirage des images d'entraînement, initialisation, augmentation, ordre des lots).

| Architecture | Images entraînement | Fine-tuning | Appareil | Entraînements | Seeds | Défauts acceptés | Bonnes pièces rejetées | Défauts acceptés (tri 3 issues) | % contrôle humain | AUC | Accuracy (seuil 0,5) | Accuracy (seuil réglé) | Seuil | Durée entraînement (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MobileNetV2 | 800 | non | CPU | 1 | 42 | 2.0 | 46.0 | 1.0 | 6.7 | 0.9979 | 0.9818 | 0.9329 | 0.1740 | 2.9 |
| MobileNetV2 | 5638 | non | CPU | 1 | 42 | 3.0 | 2.0 | 1.0 | 1.0 | 0.9998 | 0.9958 | 0.9930 | 0.3200 | 13.0 |
| PatchCore | 400 | non | CPU | 1 | 42 | 1.0 | 70.0 | 0.0 | 9.1 | 0.9863 | 0.9455 | 0.9007 | 0.0560 | 20.2 |
| PatchCore | 400 | non | GPU | 1 | 42 | 1.0 | 70.0 | 0.0 | 9.1 | 0.9863 | 0.9455 | 0.9007 | 0.0560 | 2.2 |
| ResNet50 | 800 | non | CPU | 4 | 1, 2, 3, 42 | 1.8 ± 0.5 | 32.8 ± 8.1 | 1.8 ± 0.5 | 4.7 ± 0.8 | 0.9984 ± 0.0004 | 0.9874 ± 0.0041 | 0.9518 ± 0.0109 | 0.1500 ± 0.0441 | 7.6 ± 0.6 |
| ResNet50 | 5638 | non | CPU | 1 | 42 | 2.0 | 4.0 | 1.0 | 1.1 | 0.9996 | 0.9916 | 0.9916 | 0.3590 | 27.6 |
| VGG16 | 800 | non | CPU | 1 | 42 | 2.0 | 40.0 | 1.0 | 5.6 | 0.9973 | 0.9776 | 0.9413 | 0.1080 | 14.9 |
| VGG16 | 5638 | non | CPU | 1 | 42 | 3.0 | 17.0 | 3.0 | 1.5 | 0.9983 | 0.9874 | 0.9720 | 0.0960 | 64.6 |
| YOLO11n-cls | 800 | non | GPU | 4 | 1, 2, 3, 42 | 0.2 ± 0.5 | 50.8 ± 34.9 | 0.2 ± 0.5 | 6.2 ± 2.9 | 0.9995 ± 0.0005 | 0.9948 ± 0.0021 | 0.9287 ± 0.0486 | 0.0120 ± 0.0187 | 1.7 ± 0.2 |
| YOLO11n-cls | 800 | non | CPU | 1 | 42 | 1.0 | 44.0 | 1.0 | 5.9 | 0.9988 | 0.9930 | 0.9371 | 0.0020 | 3.0 |
| YOLO11n-cls | 5638 | non | GPU | 1 | 42 | 1.0 | 0.0 | 0.0 | 0.1 | 1.0000 | 0.9986 | 0.9986 | 0.5550 | 6.1 |

### À retenir : YOLO11n-cls est instable sur les bonnes pièces rejetées

Selon la seed, YOLO rejette de **9 à 80 bonnes pièces** sur 262 (seed 1 : 9 bonnes rejetées (seuil 0.040), seed 2 : 79 bonnes rejetées (seuil 0.003), seed 3 : 80 bonnes rejetées (seuil 0.001), seed 42 : 35 bonnes rejetées (seuil 0.004)).

Explication simple : YOLO est très sûr de lui. Presque toutes les pièces défectueuses de la validation ont P(défaut) proche de 1 (médiane 1,0), sauf deux ou trois (seed 42 : 0,0029, 0,0032, 0,0042). Le seuil réglé pour en détecter 99,5 % se cale sur ces quelques défauts les moins nets, et il tombe donc **très bas** (0,001 à 0,04). À ce niveau, il suffit d'un petit changement d'entraînement pour que beaucoup de bonnes pièces, dont P(défaut) vaut 0,001 ou 0,01, passent d'un côté ou de l'autre du seuil. Le seuil dépend de 1 ou 2 images de validation, d'où l'instabilité. Les modèles Keras ont des seuils plus élevés (0,1 à 0,2) et varient beaucoup moins (ResNet50 : 21 à 39).

Conséquence : un seul entraînement de YOLO ne suffit pas pour annoncer un taux de rebut. Il faut entraîner plusieurs seeds, ou régler le seuil sur une validation plus grande.

### Effet de la quantité de données

Tableau 2 bis — Même architecture et même seed (42), entraînée sur 400 images par classe (800 images) puis sur tout le train Kaggle (5 638 images) ; validation et test identiques. Entre parenthèses, l'étendue sur les 4 seeds à 400 images par classe, quand elle existe.

| Architecture | Défauts acceptés 800 → 5638 | Bonnes pièces rejetées 800 → 5638 | % contrôle humain 800 → 5638 | AUC 800 → 5638 | Durée entraînement (min) 800 → 5638 |
|---|---|---|---|---|---|
| YOLO11n-cls | 1 (0 à 1) → 1 | 35 (9 à 80) → 0 | 5,3 (2,5 à 8,8) → 0,1 | 0,9989 (0,9989 à 0,9999) → 1 | 1,5 → 6,1 |
| MobileNetV2 | 2 → 3 | 46 → 2 | 6,7 → 1 | 0,9979 → 0,9998 | 2,9 → 13 |
| ResNet50 | 2 (1 à 2) → 2 | 21 (21 à 39) → 4 | 3,6 (3,6 à 5,3) → 1,1 | 0,9986 (0,998 à 0,9989) → 0,9996 | 7 → 27,6 |
| VGG16 | 2 → 3 | 40 → 17 | 5,6 → 1,5 | 0,9973 → 0,9983 | 14,9 → 64,6 |

Avec toutes les images, les **bonnes pièces rejetées** et la **part de contrôle humain** baissent nettement pour les 4 architectures, et sortent de la plage observée entre seeds (ResNet50, YOLO). Les **défauts acceptés**, eux, ne changent pas de façon mesurable (0 ou 1 pièce d'écart sur 453, l'ordre de la variation entre seeds). Prudence : un seul entraînement par architecture sur le dataset complet ; il faudrait plusieurs seeds pour chiffrer le gain. L'entraînement est environ 4 fois plus long.

Tableau 3 — Résultats avec et sans la pièce `cast_def_0_150` (715 puis 714 pièces de test). Cette pièce est ratée par presque tous les modèles et aucun défaut n'y est visible : il s'agit **probablement d'une erreur d'étiquette** (pas d'expert métier pour le confirmer, elle reste donc dans le test officiel). Les lignes « Vote k/4 » rejettent une pièce si au moins k des 4 modèles de référence (vgg16_20261124_102521, resnet50_20261124_105318, mobilenetv2_20261124_105704, yolo11n-cls_20261124_105740) la rejettent, chacun avec son propre seuil ; calcul fait à partir des scores enregistrés, sans réentraîner.

| Modèle | Architecture | Défauts acceptés (avec 150) | Bonnes pièces rejetées (avec 150) | Défauts acceptés (tri 3 issues) (avec 150) | % contrôle humain (avec 150) | Défauts acceptés (sans 150) | Bonnes pièces rejetées (sans 150) | Défauts acceptés (tri 3 issues) (sans 150) | % contrôle humain (sans 150) |
|---|---|---|---|---|---|---|---|---|---|
| mobilenetv2_20261124_105704 | MobileNetV2 | 2 | 46 | 1 | 6,7 | 1 | 46 | 0 | 6,7 |
| mobilenetv2_20261215_001041 | MobileNetV2 | 3 | 2 | 1 | 1 | 2 | 2 | 1 | 0,8 |
| patchcore_20261214_135246 | PatchCore | 1 | 70 | 0 | 9,1 | 1 | 70 | 0 | 9 |
| patchcore_20261214_141543 | PatchCore | 1 | 70 | 0 | 9,1 | 1 | 70 | 0 | 9 |
| resnet50_20261124_105318 | ResNet50 | 2 | 21 | 2 | 3,6 | 1 | 21 | 1 | 3,6 |
| resnet50_20261214_131456 | ResNet50 | 1 | 39 | 1 | 5,2 | 0 | 39 | 0 | 5,2 |
| resnet50_20261214_132700 | ResNet50 | 2 | 34 | 2 | 4,8 | 1 | 34 | 1 | 4,8 |
| resnet50_20261214_133935 | ResNet50 | 2 | 37 | 2 | 5,3 | 1 | 37 | 1 | 5,3 |
| resnet50_20261215_003927 | ResNet50 | 2 | 4 | 1 | 1,1 | 1 | 4 | 0 | 1,1 |
| vgg16_20261124_102521 | VGG16 | 2 | 40 | 1 | 5,6 | 1 | 40 | 1 | 5,5 |
| vgg16_20261215_015930 | VGG16 | 3 | 17 | 3 | 1,5 | 2 | 17 | 2 | 1,5 |
| **Vote 2/4** | Vote | 1 | 42 | 1 | 7,1 | 0 | 42 | 0 | 7,1 |
| yolo11n-cls_20261124_102612 | YOLO11n-cls | 1 | 44 | 1 | 5,9 | 0 | 44 | 0 | 5,9 |
| yolo11n-cls_20261124_105740 | YOLO11n-cls | 1 | 35 | 1 | 5,3 | 0 | 35 | 0 | 5,3 |
| yolo11n-cls_20261214_131543 | YOLO11n-cls | 0 | 9 | 0 | 2,5 | 0 | 9 | 0 | 2,4 |
| yolo11n-cls_20261214_132745 | YOLO11n-cls | 0 | 79 | 0 | 8,8 | 0 | 79 | 0 | 8,8 |
| yolo11n-cls_20261214_134015 | YOLO11n-cls | 0 | 80 | 0 | 8 | 0 | 80 | 0 | 8 |
| yolo11n-cls_20261214_235045 | YOLO11n-cls | 1 | 0 | 0 | 0,1 | 1 | 0 | 0 | 0,1 |

Tableau 4 — **Choix de la règle de vote sur la VALIDATION** (jamais sur le test), avec le même critère que les seuils : rappel des défauts ≥ 99,5 % en validation, puis le moins de bonnes pièces rejetées. Règle retenue : **Vote 2/4**. Le résultat sur le test (tableau 3) est donc une mesure honnête.

| k | rappel validation | défauts acceptés (val) | bonnes rejetées (val) | défauts val | bonnes val |
|---|---|---|---|---|---|
| 1 | 99.82 % | 1 | 139 | 564 | 431 |
| 2 | 99.82 % | 1 | 46 | 564 | 431 |
| 3 | 99.47 % | 3 | 14 | 564 | 431 |
| 4 | 99.47 % | 3 | 0 | 564 | 431 |

Figure — comparaison qualitative des cadres Grad-CAM et PatchCore sur les mêmes images : `rapport/localisation/gradcam_vs_patchcore.png` (python -m tests.compare_localization).
