# Récapitulatif — entraînement complet (nuit du 14 au 15/12/2026)

Les 4 architectures ont été entraînées sur **toutes les images du train Kaggle** (5 638 images : 3 194 défectueuses, 2 444 bonnes), 10 époques demandées, seed 42. La validation (995 images) et le test officiel (715 pièces) sont ceux de la préparation habituelle : même empreinte de test (`84af3e8397e72197`) et de validation (`784d58567ddf66b6`), donc les résultats sont directement comparables aux modèles à 400 images par classe.

L'entraînement s'est fait en deux fois :

1. **23:49 → 00:47** (`rapport/logs/overnight_20261214_2349.log`) : préparation complète (1 min 01 s), puis YOLO11n-cls, MobileNetV2 et ResNet50. Le lancement a été coupé par erreur pendant la 1ʳᵉ époque de VGG16, avant toute sauvegarde de VGG16 et avant la remise de la préparation d'origine.
2. **00:52 → 02:00** (`rapport/logs/overnight_20261215_0052.log`) : nouvelle préparation complète (0 min 56 s), VGG16 seul, puis remise de la préparation d'origine. Un essai à 00:51 (`overnight_20261215_0051.log`) s'est arrêté pendant la préparation, sans effet.

Temps de calcul cumulé : environ 2 h 06 min (préparations comprises, temps d'arrêt entre les deux nuits non compté).

## Résultats sur le test officiel

| Architecture | Modèle | Images train | Époques | Durée entraînement | Durée totale | Appareil | Accuracy (seuil réglé) | AUC | Défauts acceptés | Bonnes rejetées | Défauts acceptés (3 issues) | % contrôle humain | Débit (pièces/s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YOLO11n-cls | `yolo11n-cls_20261214_235045.pt` | 5638 | 9 | 6 min 04 s | 6 min 22 s | GPU | 99,86 % | 1,0000 | 1 / 453 | 0 / 262 | 0 | 0,1 % | 95 |
| MobileNetV2 | `mobilenetv2_20261215_001041.keras` | 5638 | 10 | 12 min 58 s | 13 min 52 s | CPU | 99,30 % | 0,9998 | 3 / 453 | 2 / 262 | 1 | 1,0 % | 63 |
| ResNet50 | `resnet50_20261215_003927.keras` | 5638 | 10 | 27 min 37 s | 29 min 03 s | CPU | 99,16 % | 0,9996 | 2 / 453 | 4 / 262 | 1 | 1,1 % | 25 |
| VGG16 | `vgg16_20261215_015930.keras` | 5638 | 10 | 64 min 35 s | 67 min 28 s | CPU | 97,20 % | 0,9983 | 3 / 453 | 17 / 262 | 3 | 1,5 % | 13 |

Seuil réglé sur la validation (rappel visé 99,5 %), facteur de doute 2. YOLO s'est arrêté à 9 époques sur 10 (arrêt automatique d'Ultralytics). Durées d'entraînement lues dans les fichiers `.json` des modèles, durées totales (entraînement + calcul du seuil + évaluation) dans les journaux.

Pièces défectueuses acceptées : `cast_def_0_150` (étiquette probablement fausse, voir `rapport/comparaison_modeles.md`) pour MobileNetV2, ResNet50 et VGG16 ; `cast_def_0_1591` pour ces trois modèles aussi ; en plus `new__0_7229` (MobileNetV2), `cast_def_0_2483` (VGG16). YOLO ne rate que `cast_def_0_2102`.

## Comparaison avec les modèles à 400 images par classe (800 images)

Référence : le modèle seed 42 de chaque architecture (même seed que le nouveau modèle). Entre parenthèses, l'étendue observée sur les 4 seeds (1, 2, 3, 42) quand elle existe : elle montre la variation due au seul hasard de l'entraînement.

| Architecture | Défauts acceptés 800 → 5 638 | Bonnes rejetées 800 → 5 638 | % contrôle humain 800 → 5 638 | AUC 800 → 5 638 | Durée entraînement 800 → 5 638 (min) |
|---|---|---|---|---|---|
| YOLO11n-cls (GPU) | 1 (0 à 1) → 1 | 35 (9 à 80) → **0** | 5,3 (2,5 à 8,8) → 0,1 | 0,9989 (0,9989 à 0,9999) → 1,0000 | 1,5 → 6,1 |
| MobileNetV2 | 2 → 3 | 46 → **2** | 6,7 → 1,0 | 0,9979 → 0,9998 | 2,9 → 13,0 |
| ResNet50 | 2 (1 à 2) → 2 | 21 (21 à 39) → **4** | 3,6 (3,6 à 5,3) → 1,1 | 0,9986 (0,9980 à 0,9989) → 0,9996 | 7,0 → 27,6 |
| VGG16 | 2 → 3 | 40 → **17** | 5,6 → 1,5 | 0,9973 → 0,9983 | 14,9 → 64,6 |

Ce qu'on peut en dire, prudemment :

- **Bonnes pièces rejetées et contrôle humain** : forte baisse pour les 4 architectures, dans le même sens à chaque fois, et en dessous de toute la plage observée entre seeds à 400 images par classe (ResNet50 et YOLO). C'est l'effet le plus net : avec plus d'images, les scores des bonnes et des mauvaises pièces sont mieux séparés, et le seuil réglé sur la validation remonte pour 3 architectures sur 4 (MobileNetV2 0,17 → 0,32 ; ResNet50 0,14 → 0,36 ; YOLO 0,004 → 0,56, loin de la zone instable décrite pour YOLO ; VGG16 0,11 → 0,10).
- **Défauts acceptés** : pas d'amélioration mesurable (écarts de 0 ou 1 pièce sur 453, soit l'ordre de grandeur de la variation entre seeds). Les défauts restants sont surtout `cast_def_0_150` et `cast_def_0_1591`, ratés aussi à 400 images par classe.
- **AUC** : légère hausse partout, mais elle était déjà très proche de 1 ; l'écart n'est pas interprétable seul.
- **Durée** : environ 4 fois plus longue pour 7 fois plus d'images (le calcul du seuil et l'évaluation ne dépendent pas de la taille du train).
- **Limite** : un seul entraînement par architecture sur le dataset complet (seed 42). Pour annoncer un gain chiffré, il faudrait plusieurs seeds sur le dataset complet. Le débit de YOLO (95 pièces/s contre 388) dépend de la charge du PC au moment de l'évaluation, pas des données : le modèle a exactement la même taille.

## Vérifications

- Modèles existants **inchangés** : seuls les 12 fichiers des 4 nouveaux modèles ont été créés ou modifiés dans `artifacts/` depuis 23:49 (vérifié sur les dates de fichiers et `git status`) ; aucune sauvegarde partielle du VGG16 interrompu.
- Cohérence évaluation = prédiction (écart max de P(défaut)) : YOLO11n-cls 1,4e-08, MobileNetV2 5,6e-08, ResNet50 2,8e-07, VGG16 2,2e-06 (les 3 premiers recalculés le 15/12, le journal de la première nuit ne les contenant pas).
- Préparation d'origine remise : 400 images par classe en train, seed 42, empreintes de test `84af3e8397e72197` et de validation `784d58567ddf66b6` (recalculées sur les fichiers).
- Les 4 modèles apparaissent dans la page 4 (Évaluation), à côté des modèles à 400 images par classe (colonne « Images/classe (max) » = « toutes »). Le vote 2/4 reste calculé sur les modèles à 400 images par classe.
