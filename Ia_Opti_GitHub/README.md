# Contrôle qualité de pièces de fonderie par IA

Application Streamlit de tri en sortie de production : à partir de la photo d'une pièce (ou d'un lot),
elle décide **ACCEPTÉ / REJET / CONTRÔLE HUMAIN**, montre la zone suspecte (Grad-CAM) et compare
plusieurs modèles d'IA : **VGG16, ResNet50, MobileNetV2** (Keras / TensorFlow) et **YOLO11n-cls**
(Ultralytics / PyTorch).

## Démarrage rapide (Windows)

Il faut seulement **Python 3.12** ([python.org](https://www.python.org/downloads/), cocher « Add python.exe to PATH »).

1. Télécharger le projet : bouton vert **Code → Download ZIP**, puis extraire le dossier.
2. Double-cliquer sur **`installer.bat`** (une seule fois, 10 à 20 min, environ 3 Go installés dans `.venv`).
3. Double-cliquer sur **`lancer.bat`** : l'application s'ouvre dans le navigateur.

Deux modèles déjà entraînés sont fournis dans `artifacts/` (**MobileNetV2** et **YOLO11n-cls**) : les pages
**Prédiction** et **Tri d'un lot** marchent tout de suite, sans dataset ni entraînement. Des images de test
sont dans `exemples/` (`cast_def_…` = pièce défectueuse, `cast_ok_…` = pièce conforme).

Pour entraîner d'autres modèles (VGG16, ResNet50…) ou faire l'évaluation complète, double-cliquer sur
**`telecharger_dataset.bat`**, puis indiquer le dossier affiché dans la page **Données** de l'application.

## Installation manuelle (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch en version CPU (≈ 200 Mo au lieu de ≈ 2,5 Go pour la version GPU)
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
streamlit run app.py
```

Pas de GPU nécessaire. **Option GPU NVIDIA** (accélère YOLO seulement ; il faut un pilote compatible
CUDA 13.2 ou plus, `nvidia-smi` l'indique) : remplacer la ligne PyTorch par
`python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132`
(≈ 2,5–3 Go). L'app utilise alors le GPU automatiquement pour YOLO, en désactivant TF32 pour garder des
P(défaut) identiques, et l'indique dans le tableau de comparaison. TensorFlow, lui, n'utilise plus le GPU
sous Windows natif depuis la version 2.11.
Au premier entraînement de chaque architecture, les poids pré-entraînés sont téléchargés :
VGG16 ≈ 58 Mo, ResNet50 ≈ 94 Mo, MobileNetV2 ≈ 9 Mo (dans `~/.keras/models`), yolo11n-cls ≈ 6 Mo
(dans `artifacts/weights/`).

## Dataset

*Casting product image data for quality inspection* (Kaggle, `ravirajsinh45/real-life-industrial-dataset-of-casting-product`) :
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
   (15 %, seed 42). Option « images max par classe » (ex. 400) pour entraîner vite sur un PC portable.
   Le recadrage est optionnel (désactivé par défaut). Résultat : `data/prepared/{train,val,test}/<classe>`.
3. **Entraînement** : choisir l'architecture, la classe « défaut » et le nombre d'époques ; fine-tuning du
   dernier bloc en option (lent sur processeur). Après l'entraînement, le **seuil de tri** est calculé sur la
   validation : c'est le seuil le plus haut qui détecte au moins 99,5 % des défauts. Il est enregistré avec
   le facteur de doute (2) et la durée d'entraînement.
4. **Évaluation** : sur le test, on obtient l'accuracy, l'AUC, les matrices de confusion au seuil réglé et au
   seuil 0,5, les pièces défectueuses **acceptées** (l'erreur la plus grave) et les bonnes pièces rejetées,
   la répartition des 3 issues et le débit. Un tableau compare tous les modèles (graphique et export CSV).
   On peut aussi recalculer le seuil d'un modèle (autre rappel visé, autre facteur de doute) sans le
   réentraîner.
5. **Prédiction** : une photo donne une grosse décision en couleur, P(défaut) et le Grad-CAM. Les curseurs
   seuil et facteur de doute montrent l'effet du réglage en direct.
6. **Tri d'un lot** : plusieurs images ou un dossier donnent un tableau des décisions, le taux de rebut,
   le débit et un export CSV.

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

Ordres de grandeur sur cette machine pour un entraînement **complet** (5 638 images d'entraînement,
10 époques, sans fine-tuning) : YOLO11n-cls ≈ 10–15 min sur CPU et ≈ 5–8 min sur GPU, MobileNetV2
≈ 10–15 min, ResNet50 ≈ 35–45 min, VGG16 ≈ 55–60 min. Le fine-tuning multiplie environ par 1,5 à 2 la durée de chaque époque.

## Organisation du code

- `app.py`, `pages/` : interface Streamlit, sans logique de modèle ; `src/ui.py` : éléments communs.
- `src/services/` : import (`datasets`), préparation (`preprocessing`), prétraitement unique (`imaging`),
  architectures, entraînement Keras (`training`) et YOLO (`yolo_training`), suivi en arrière-plan (`jobs`),
  décision et seuil (`decision`), évaluation, prédiction, Grad-CAM.
- `src/repositories/` : sauvegarde des modèles (`.keras` / `.pt`), des métadonnées JSON et des évaluations.
- `tests/run_pipeline.py` : parcours complet en ligne de commande et test de cohérence ;
  `tests/test_pages.py` : ouverture des pages et tri d'un dossier ; `tests/test_jobs.py` : entraînement en
  arrière-plan ; `tests/retune_models.py` : nouveau seuil et réévaluation de modèles existants.
- `controle_qualite_fonderie_1.ipynb`, `controle_qualite.py` : références de la méthode (Colab), non utilisées par l'app.
- `interface_diagnostic.py` : ancienne interface de bureau, conservée comme référence.

`data/`, `.venv/` et les poids `*.pt` sont exclus de Git, sauf les deux modèles fournis dans `artifacts/`
(MobileNetV2 et YOLO11n-cls, avec leurs métadonnées et leur évaluation). VGG16 (59 Mo) et ResNet50 (97 Mo)
ne sont pas fournis : ils se réentraînent depuis l'application.
