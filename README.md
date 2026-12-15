# Contrôle qualité de pièces de fonderie par IA

Application Streamlit de tri en sortie de production : à partir de la photo d'une pièce (ou d'un lot),
elle décide **ACCEPTÉ / REJET / CONTRÔLE HUMAIN**, montre la zone suspecte (Grad-CAM ou carte d'anomalie,
avec des cadres) et compare plusieurs modèles d'IA : **VGG16, ResNet50, MobileNetV2** (Keras / TensorFlow),
**YOLO11n-cls** (Ultralytics / PyTorch) et **PatchCore** (détection d'anomalies, PyTorch). Une page
d'annotation assistée prépare l'entraînement d'un **détecteur YOLO11n** qui donne le **type** de défaut.

## Démarrage rapide (Windows)

Il faut seulement **Python 3.12** ([python.org](https://www.python.org/downloads/), cocher « Add python.exe
to PATH ») et une connexion internet.

1. **Cloner** le dépôt : `git clone https://github.com/LuluOffr/Ia_Opti.git` (ou bouton vert
   **Code → Download ZIP**, puis extraire le dossier).
2. Double-cliquer sur **`installer.bat`** (une seule fois, 10 à 20 min, environ 3,5 Go) : il crée `.venv`,
   installe les bibliothèques puis **télécharge les modèles lourds** des Releases
   [v2](https://github.com/LuluOffr/Ia_Opti/releases/tag/v2) et
   [v3](https://github.com/LuluOffr/Ia_Opti/releases/tag/v3) dans `artifacts/`
   (`telecharger_modeles.bat`, environ 600 Mo ; à relancer seul en cas de coupure : les fichiers déjà
   complets ne sont pas retéléchargés).
3. **Seulement pour entraîner ou évaluer** : double-cliquer sur **`telecharger_dataset.bat`**. Il télécharge
   le dataset Kaggle (≈ 120 Mo), le prépare comme pour les résultats publiés (400 images par classe,
   seed 42) et vérifie les empreintes du test (`84af3e8397e72197`) et de la validation (`784d58567ddf66b6`).
   Les pages **Prédiction**, **Tri d'un lot** et **Annotation** n'en ont pas besoin.
4. Double-cliquer sur **`lancer.bat`** : l'application s'ouvre dans le navigateur, après une courte vidéo
   d'introduction (touche Échap ou clic pour la passer ; bouton « Revoir l'intro » en bas du menu).

**Modèles** : les 17 modèles du tableau de comparaison sont disponibles après `installer.bat`. Les modèles
« dataset complet » (5 638 images d'entraînement, seed 42) s'ajoutent à ceux entraînés sur 400 images par classe.

| Modèle | Fichiers | Taille | Où |
|---|---|---|---|
| MobileNetV2 | `mobilenetv2_20261124_105704` | 10,9 Mo | dépôt (`artifacts/`) |
| MobileNetV2, dataset complet | `mobilenetv2_20261215_001041` | 10,9 Mo | dépôt |
| YOLO11n-cls | `yolo11n-cls_20261124_105740` + 4 seeds (`_102612`, `_131543`, `_132745`, `_134015`) | 3,2 Mo chacun | dépôt |
| YOLO11n-cls, dataset complet | `yolo11n-cls_20261214_235045` | 3,2 Mo | dépôt |
| PatchCore | `patchcore_20261214_135246` (GPU) et `_141543` (CPU) | 12,6 Mo chacun | dépôt |
| VGG16 | `vgg16_20261124_102521` | 59,5 Mo | [Release v2](https://github.com/LuluOffr/Ia_Opti/releases/tag/v2) |
| VGG16, dataset complet | `vgg16_20261215_015930` | 59,5 Mo | [Release v3](https://github.com/LuluOffr/Ia_Opti/releases/tag/v3) |
| ResNet50 | `resnet50_20261124_105318` + 3 seeds (`_131456`, `_132700`, `_133935`) | 97,1 Mo chacun | [Release v2](https://github.com/LuluOffr/Ia_Opti/releases/tag/v2) |
| ResNet50, dataset complet | `resnet50_20261215_003927` | 97,1 Mo | [Release v3](https://github.com/LuluOffr/Ia_Opti/releases/tag/v3) |

Chaque modèle a son fichier de poids (`.keras` ou `.pt`), ses métadonnées (`.json`), son évaluation sur le
test (`.eval.json`) et, pour la plupart, ses scores de validation (`.val.json`, utilisés par le vote).
PatchCore télécharge une seule fois les poids WideResNet50 (≈ 130 Mo) et reste lent sans GPU (quelques
secondes par pièce).

**Images d'exemple** dans `exemples/` : 4 pièces défectueuses (`cast_def_…`) et 4 conformes (`cast_ok_…`).
Elles viennent du jeu de test du dataset *Casting product image data for quality inspection*, publié sur
Kaggle par **Ravirajsinh Dabhi** (`ravirajsinh45`) :
<https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product>.
Conditions d'utilisation : voir la page Kaggle du dataset.

**Vidéo d'introduction** : réalisée par **Kevin Downey Junior** (`static/intro.mp4`, image d'attente
`static/intro_poster.jpg`) ; voir [outils/intro/README.md](outils/intro/README.md).

### Aperçu

| Contrôle d'une pièce (PatchCore : carte d'anomalie et cadres) | Tri d'un lot |
|---|---|
| ![Prédiction](rapport/captures/5_prediction_defaut_patchcore.png) | ![Tri d'un lot](rapport/captures/6_tri_lot.png) |

Toutes les pages : [rapport/captures/](rapport/captures/).

## Installation manuelle (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch en version CPU (≈ 200 Mo au lieu de ≈ 2,5 Go pour la version GPU)
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
# Facultatif (captures du rapport) : python -m pip install -r requirements-rapport.txt ; python -m playwright install chromium
```

Pas de GPU nécessaire. **Option GPU NVIDIA** (accélère YOLO et PatchCore ; il faut un pilote compatible
CUDA 13.2 ou plus, `nvidia-smi` l'indique) : remplacer la ligne PyTorch par
`python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132`
(≈ 2,5–3 Go). L'app utilise alors le GPU automatiquement pour YOLO et PatchCore, en désactivant TF32 pour
garder des P(défaut) identiques, et l'indique dans le tableau de comparaison. TensorFlow, lui, n'utilise plus
le GPU sous Windows natif depuis la version 2.11.
Au premier entraînement de chaque architecture, les poids pré-entraînés sont téléchargés :
VGG16 ≈ 58 Mo, ResNet50 ≈ 94 Mo, MobileNetV2 ≈ 9 Mo (dans `~/.keras/models`), yolo11n-cls ≈ 6 Mo et
yolo11n (détection) ≈ 5 Mo (dans `artifacts/weights/`), WideResNet50 pour PatchCore ≈ 130 Mo (dans
`~/.cache/torch`).

## Dataset

*Casting product image data for quality inspection*, Ravirajsinh Dabhi, Kaggle
([`ravirajsinh45/real-life-industrial-dataset-of-casting-product`](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)) :
vues de dessus de roues de pompe en fonte, 300×300, niveaux de gris. Classes `def_front` (défaut) et `ok_front` (conforme).

| Split | def_front | ok_front | Total |
|---|---|---|---|
| train | 3 758 | 2 875 | 6 633 |
| test | 453 | 262 | 715 |

Téléchargement (aucun compte Kaggle n'a été nécessaire pour ce dataset public) :

```powershell
$env:KAGGLEHUB_CACHE = "$PWD\data\kaggle"
python -c "import kagglehub; print(kagglehub.dataset_download('ravirajsinh45/real-life-industrial-dataset-of-casting-product'))"
```

Le dossier `casting_512x512` (non découpé) est ignoré automatiquement. Remarque : le train Kaggle contient
déjà des images augmentées, donc une même pièce peut se retrouver en train et en validation. La validation
est donc optimiste : les chiffres à présenter sont ceux du **test**.

## Parcours dans l'application

1. **Données** : indiquer le dossier téléchargé (ou un ZIP). Le découpage train/test de Kaggle est reconnu.
2. **Préparation** : le test officiel est gardé complet ; la validation est tirée au hasard dans le train
   (15 %, seed 42, jamais modifiée). Option « images max par classe » (ex. 400) pour entraîner vite sur un
   PC portable, avec sa propre **seed de tirage**. Le recadrage est optionnel (désactivé par défaut).
   Résultat : `data/prepared/{train,val,test}/<classe>`.
3. **Entraînement** : choisir l'architecture, la classe « défaut », le nombre d'époques et la **seed
   d'entraînement** ; fine-tuning du dernier bloc en option (lent sur processeur). Après l'entraînement, le
   **seuil de tri** est calculé sur la validation : c'est le seuil le plus haut qui détecte au moins 99,5 % des
   défauts. Il est enregistré avec le facteur de doute (2) et la durée d'entraînement.
4. **Évaluation** : sur le test, on obtient l'accuracy, l'AUC, les matrices de confusion au seuil réglé et au
   seuil 0,5, les pièces défectueuses **acceptées** (l'erreur la plus grave) et les bonnes pièces rejetées,
   la répartition des 3 issues et le débit. Le tableau compare **tous les modèles évalués sur le même test**
   (même empreinte), même issus de préparations différentes, avec leur seed, la moyenne ± écart-type par
   architecture et une ligne « Vote 2/4 ». On peut recalculer le seuil d'un modèle sans le réentraîner.
**Choix du modèle** (pages Prédiction et Tri d'un lot) : la liste montre un modèle par architecture, le plus
récent entraîné sur le dataset complet (sinon le plus récent), avec un nom lisible ; ResNet50 dataset complet,
conseillé, est en tête et présélectionné. La case **« Afficher toutes les versions »** donne tous les modèles
(seeds, tailles de dataset). Le nom de fichier reste affiché sous la liste et le choix est conservé d'une
page à l'autre.

5. **Prédiction** : une photo donne une grosse décision en couleur, P(défaut), la carte de localisation
   (Grad-CAM pour Keras, carte d'anomalie pour PatchCore) et les **cadres** des zones suspectes (curseurs de
   seuil et de taille). Si un détecteur a été entraîné (page 7) : cadres + **type de défaut** + confiance.
6. **Tri d'un lot** : plusieurs images ou un dossier donnent un tableau des décisions, le taux de rebut,
   le débit, le **type de défaut dominant** (si un détecteur existe), l'export CSV et la localisation de
   n'importe quelle pièce du lot.
7. **Annotation assistée** : export de cadres candidats (PatchCore, sinon Grad-CAM) au format YOLO / COCO /
   Label Studio, import des annotations corrigées par l'équipe, entraînement et mesure du détecteur YOLO11n
   (mAP50, mAP50-95, rappel par type). Mode d'emploi : [rapport/guide_annotation.md](rapport/guide_annotation.md).

## Méthode

- **Un seul prétraitement** ([src/services/imaging.py](src/services/imaging.py)) pour l'entraînement,
  l'évaluation, la prédiction, le tri de lot et le Grad-CAM. La chaîne est : PIL RGB, redimensionnement PIL
  bilinéaire 224×224, puis `preprocess_input` propre à l'architecture. L'augmentation (rotations, flips,
  zoom, contraste) n'a lieu qu'à l'entraînement. YOLO utilise le prétraitement d'Ultralytics et reçoit
  toujours des images PIL. Le test [tests/run_pipeline.py](tests/run_pipeline.py) vérifie que la même image
  donne la même P(défaut) en évaluation et en prédiction.
- **Transfert d'apprentissage** : le réseau pré-entraîné sur ImageNet est gelé et une tête
  `GlobalAveragePooling → Dense 256 → Dropout 0,5 → softmax 2 classes` est ajoutée. Le modèle utilise
  `class_weight` (compensation du déséquilibre) et `EarlyStopping(restore_best_weights=True)`.
- **Décision à 3 issues** : REJET si P(défaut) ≥ seuil, ACCEPTÉ sinon, et CONTRÔLE HUMAIN si la
  pièce est dans la zone de doute.
- **Zone de doute en logit** : logit(p) = ln(p / (1 − p)) est le logarithme de la « cote » de défaut. Une
  pièce part en contrôle humain si sa cote est comprise entre cote(seuil) ÷ 2 et cote(seuil) × 2, soit
  |logit(p) − logit(seuil)| < ln 2. Une marge fixe (±0,10) ne convenait pas : avec un seuil de 0,03, elle
  envoyait en contrôle humain toutes les pièces sous 0,13, c'est-à-dire presque toutes les bonnes pièces.
  La règle [seuil/2 ; 2×seuil] ne convenait pas non plus pour les seuils élevés : avec 0,84, elle donnait
  [0,42 ; 1], et même les rejets certains partaient en contrôle humain. Le logit se comporte bien dans
  les deux cas :

  | Seuil | 0,004 | 0,08 | 0,20 | 0,50 | 0,84 |
  |---|---|---|---|---|---|
  | Zone de doute | [0,002 ; 0,008] | [0,04 ; 0,15] | [0,11 ; 0,33] | [0,33 ; 0,67] | [0,72 ; 0,91] |

- **Rappel visé 99,5 %** au lieu de 99 % : la validation, tirée du train Kaggle qui contient des images
  augmentées, est un peu optimiste. À 99 %, le test ne détectait que 98,4 à 98,9 % des défauts.
- **Empreinte du test** : hachage de la liste « classe/fichier : taille » des images de test, enregistré dans
  la préparation, les modèles et les évaluations. Deux modèles ne sont comparés que s'ils ont été évalués
  sur exactement les mêmes images ([tests/backfill_fingerprints.py](tests/backfill_fingerprints.py) l'a
  ajoutée aux anciens modèles).
- **Seeds** : seed de découpage (validation / test, toujours 42), seed de tirage des N images par classe,
  seed d'entraînement (initialisation, augmentation, ordre des lots). Avec 4 seeds, le nombre de défauts
  acceptés varie déjà de 1 à 2 pièces pour un même modèle : un écart de 1 ou 2 pièces entre deux
  architectures n'est pas significatif (voir `rapport/comparaison_modeles.md`).
- **PatchCore** ([src/services/patchcore.py](src/services/patchcore.py), implémentation légère) : un
  WideResNet50-2 pré-entraîné (non réentraîné) décrit chaque zone de l'image (couches layer2 et layer3). La
  banque contient les zones des pièces **bonnes** du train, réduites par coreset (16 384 au plus). Le score
  d'une pièce est la distance de sa zone la plus anormale à la banque. Ce score est converti en P(défaut) par
  une régression logistique ajustée sur la validation ; le seuil y est réglé comme pour les autres modèles.
  Une carte d'anomalie pixel par pixel est produite. Le prétraitement est le même partout et les lots sont
  de taille fixe : une pièce a exactement le même score seule ou dans un lot (test de cohérence : écart 0).
- **Cadres sans annotation** ([src/services/localization.py](src/services/localization.py)) : la carte est
  seuillée (Grad-CAM : 50 % du maximum ; PatchCore : 85 % du maximum et au-dessus du niveau du seuil de tri),
  découpée en composantes connexes, puis chaque zone assez grande donne un cadre englobant.
- **Détection avec type de défaut** ([src/services/detection.py](src/services/detection.py)) : YOLO11n
  entraîné uniquement sur des cadres **dessinés et validés par l'équipe** (format YOLO dans `data/yolo_det/`).

## Limites de la localisation

- Le dataset Kaggle n'a **aucun cadre ni masque** : les cadres issus du Grad-CAM et de PatchCore sont montrés
  **qualitativement**. Aucun score de localisation n'est calculé tant que des cadres n'ont pas été annotés
  par des humains.
- Le Grad-CAM vient d'une grille 7×7 (ResNet50, VGG16) : ses zones sont grossières. Quand P(défaut) est
  presque nulle, la carte n'a pas de sens et peut pointer le fond.
- PatchCore signale ce qui est **inhabituel** et pas forcément un défaut : reflets, éclairage différent
  (photos `new__…`), traces d'usinage. Il produit donc quelques cadres en trop.
- Les cadres automatiques servent de **candidats** pour l'annotation, jamais de vérité. Les mesures de
  détection (mAP, rappel par type) n'ont de valeur que sur des images de test annotées à la main.

## Comparaison des modèles

Commande de référence (sans interface) :

```powershell
python -m tests.run_pipeline --dataset data\kaggle\datasets\ravirajsinh45\real-life-industrial-dataset-of-casting-product\versions\2 --max 400 --epochs 10 --archs VGG16 ResNet50 MobileNetV2 YOLO11n-cls
```

Résultats du 24/11/2026 : PC portable Ryzen 5 6600H + RTX 3050 Ti, 400 images par classe en entraînement,
10 époques, sans fine-tuning, rappel visé 99,5 %, facteur de doute 2. Test officiel complet : 715 pièces,
dont 453 défectueuses et 262 bonnes.

| | VGG16 | ResNet50 | MobileNetV2 | YOLO11n-cls (CPU) | YOLO11n-cls (GPU) |
|---|---|---|---|---|---|
| Durée d'entraînement | 14,9 min | 7,0 min | 2,9 min | 3,0 min | 1,5 min |
| Accuracy (seuil 0,5) | 97,8 % | 99,3 % | 98,2 % | 99,3 % | 99,6 % |
| AUC | 0,997 | 0,999 | 0,998 | 0,999 | 0,999 |
| Seuil réglé (validation) | 0,108 | 0,139 | 0,174 | 0,002 | 0,004 |
| **Défauts acceptés** au seuil réglé | 2 | 2 | 2 | 1 | 1 |
| Bonnes pièces rejetées au seuil réglé | 40 | 21 | 46 | 44 | 35 |
| Défauts acceptés, tri à 3 issues | 1 | 2 | 1 | 1 | 1 |
| Part en contrôle humain | 5,6 % | 3,6 % | 6,7 % | 5,9 % | 5,3 % |
| Débit (chargement compris) | 17 pièces/s | 23 pièces/s | 62 pièces/s | 202 pièces/s (CPU) | 388 pièces/s (GPU) |
| Taille du fichier | 59,5 Mo | 97,1 Mo | 10,9 Mo | 3,2 Mo | 3,2 Mo |

Les modèles Keras tournent toujours sur le processeur. Pour YOLO, l'appareil utilisé est indiqué dans le
tableau de l'app.

Compléments du 14/12/2026 (détails et tableaux : [rapport/comparaison_modeles.md](rapport/comparaison_modeles.md)) :

| | YOLO11n-cls (GPU), 4 seeds | ResNet50, 4 seeds | PatchCore (GPU) | Vote 2/4 |
|---|---|---|---|---|
| Défauts acceptés (seuil réglé) | 0,25 ± 0,5 | 1,75 ± 0,5 | 1 | 1 (0 sans `cast_def_0_150`) |
| Bonnes pièces rejetées | 50,8 ± 34,9 (de 9 à 80) | 32,8 ± 8,1 | 70 | 42 |
| AUC | 0,9995 ± 0,0005 | 0,9984 ± 0,0004 | 0,986 | — |
| Durée d'entraînement | 1,7 min | 7,6 min | 2,2 min (20 min sur CPU) | — |

- Les écarts de défauts acceptés entre architectures (0 à 2 pièces sur 453) **ne sont pas significatifs**.
- `cast_def_0_150` est ratée par presque tous les modèles et ne montre aucun défaut visible : c'est
  probablement une erreur d'étiquette. Elle reste dans le test, et les résultats sont donnés avec et sans
  elle.
- Le seuil de YOLO, très bas (0,001 à 0,04), rend son nombre de bonnes pièces rejetées instable d'une seed
  à l'autre.
- La règle de vote (2 modèles sur 4) a été choisie sur la validation.

### Effet de la quantité de données (15/12/2026)

Les 4 architectures ont été réentraînées sur **tout le train Kaggle** (5 638 images au lieu de 800, seed 42,
10 époques, sans fine-tuning ; validation et test identiques). Avec plus d'images, les bonnes pièces
rejetées et la part de contrôle humain baissent nettement pour les 4 architectures, mais les défauts
acceptés ne changent pas de façon mesurable ; un seul entraînement par architecture ne suffit pas pour
chiffrer le gain avec certitude.

| Seed 42, 800 → 5 638 images | YOLO11n-cls (GPU) | MobileNetV2 | ResNet50 | VGG16 |
|---|---|---|---|---|
| **Défauts acceptés** (seuil réglé) | 1 → 1 | 2 → 3 | 2 → 2 | 2 → 3 |
| Bonnes pièces rejetées | 35 → 0 | 46 → 2 | 21 → 4 | 40 → 17 |
| Part en contrôle humain | 5,3 % → 0,1 % | 6,7 % → 1,0 % | 3,6 % → 1,1 % | 5,6 % → 1,5 % |
| AUC | 0,9989 → 1,0000 | 0,9979 → 0,9998 | 0,9986 → 0,9996 | 0,9973 → 0,9983 |
| Durée d'entraînement | 1,5 → 6,1 min | 2,9 → 13,0 min | 7,0 → 27,6 min | 14,9 → 64,6 min |

- Un écart de 0 ou 1 défaut accepté sur 453 reste dans la variation observée entre seeds : il **n'est
  pas significatif**.
- La baisse des bonnes pièces rejetées va dans le même sens pour les 4 architectures et sort de la plage
  observée entre seeds à 800 images (ResNet50 : 21 à 39, YOLO : 9 à 80). Elle reste à confirmer avec
  plusieurs seeds sur le dataset complet.
- L'entraînement est environ 4 fois plus long. Le fine-tuning multiplie environ par 1,5 à 2 la durée de
  chaque époque.

Détails : [rapport/recap_entrainement_complet.md](rapport/recap_entrainement_complet.md) et le tableau 2 bis de
[rapport/comparaison_modeles.md](rapport/comparaison_modeles.md).

## Organisation du code

- `app.py`, `pages/` : interface Streamlit, sans logique de modèle ; `src/ui.py` : éléments communs.
- `src/services/` : import (`datasets`), préparation (`preprocessing`), prétraitement unique (`imaging`),
  architectures, entraînement Keras (`training`) et YOLO (`yolo_training`), suivi en arrière-plan (`jobs`),
  décision et seuil (`decision`), évaluation, prédiction, Grad-CAM.
- `src/repositories/` : sauvegarde des modèles (`.keras` / `.pt`), des métadonnées JSON et des évaluations.
- `tests/run_pipeline.py` : parcours complet en ligne de commande et test de cohérence (`--seed`,
  `--sample-seed`) ; `tests/test_pages.py` : ouverture des pages et tri d'un dossier ; `tests/test_jobs.py` :
  entraînement en arrière-plan ; `tests/retune_models.py` : nouveau seuil et réévaluation de modèles existants.
- `tests/run_seeds.ps1` : robustesse (3 seeds) ; `tests/run_overnight.ps1` / `.py` : entraînement complet de
  nuit ; `tests/report_missed_defects.py`, `tests/make_report.py`, `tests/capture_pages.py` : matériel du
  rapport (`rapport/`) ; `tests/preannotate.py` : cadres candidats pour l'annotation.
- `controle_qualite_fonderie_1.ipynb` : notebook de référence de la méthode (Colab), non utilisé par l'app.
- `archives/` : fichiers historiques conservés pour mémoire, non utilisés par l'app : première version du
  notebook (`controle_qualite_fonderie.ipynb`), `controle_qualite.py` (module d'inférence du notebook) et
  `interface_diagnostic.py` (ancienne interface de bureau).
- `rapport/` : matériel pour le rapport (tableaux, figures, captures, guide d'annotation) ; `exemples/` :
  images de test ; `docs/` : notice d'utilisation.
- `installer.bat`, `lancer.bat`, `telecharger_modeles.bat`, `telecharger_dataset.bat` : installation, lancement,
  téléchargement des modèles des Releases v2 et v3 et du dataset préparé (scripts Python dans `outils/`).
- `src/theme.py`, `src/theme.css`, `static/` : thème clair « Liquid Glass », logo et vidéo d'introduction.

`data/`, `.venv/`, les poids téléchargés et les modèles entraînés (`artifacts/`, `*.pt`) sont exclus de Git,
**sauf les modèles légers fournis** (2 MobileNetV2, 6 YOLO11n-cls, 2 PatchCore, avec leurs métadonnées et leur
évaluation). Les modèles VGG16 (59 Mo) et ResNet50 (97 Mo) dépassent la limite de 50 Mo conseillée par GitHub :
ceux à 400 images par classe sont dans la Release v2, ceux entraînés sur le dataset complet dans la Release v3, et sont téléchargés par `telecharger_modeles.bat`.
