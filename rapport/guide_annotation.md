# Guide d'annotation des défauts — pièces de fonderie

**But** : dessiner un cadre autour de **chaque** défaut visible et lui donner son **type**. Ces annotations
serviront à entraîner un modèle qui dit **où** est le défaut et **lequel** (YOLO11n en détection), puis à
mesurer sa qualité sur des images qu'il n'a jamais vues.

> Les cadres déjà présents sur les images sont des **candidats automatiques** (carte d'anomalie PatchCore
> ou Grad-CAM). Ils sont souvent trop grands, mal placés, en trop ou manquants. **Ce ne sont pas des
> réponses** : chaque image doit être vérifiée et corrigée par une personne.

## 1. Ce qu'il y a à annoter

Les fichiers sont dans `data/yolo_det_candidats/` (générés par la page **7 · Annotation assistée**, bouton
« Générer les cadres candidats », ou `python -m tests.preannotate`) :

| Dossier | Contenu |
|---|---|
| `images/train/` | ≈ 200 pièces défectueuses + 10 pièces bonnes (entraînement) |
| `images/test/` | ≈ 50 pièces défectueuses + 10 pièces bonnes, **tirées du test officiel** (mesure finale) |
| `labels/…`, `coco_*.json`, `label_studio_tasks.json` | cadres candidats, type « a_classer » |
| `apercu/` | quelques images avec leurs cadres candidats |

Les pièces bonnes (`cast_ok_…`) ne doivent avoir **aucun cadre** : elles apprennent au modèle à ne rien
signaler sur une pièce saine.

## 2. Types de défauts (liste PROPOSÉE, à valider par Émile)

Exemples : `rapport/annotation/exemples_types_defauts.png`.

| Type (nom exact) | Ce qu'on voit | Exemples |
|---|---|---|
| `trou` | petit trou sombre et rond **à l'intérieur** d'une surface (soufflure, piqûre) | cast_def_0_1499, new__0_7229 |
| `manque_matiere` | encoche ou ébréchure : de la matière **manque sur un bord** (bord extérieur ou anneau intérieur) | cast_def_0_663, cast_def_0_1424 |
| `bavure` | matière **en trop** : bord extérieur irrégulier, débordant, dentelé | cast_def_0_3388, cast_def_0_1211 |
| `fissure` | **trait fin**, souvent radial (du centre vers le bord), ou rayure nette | cast_def_0_5251, cast_def_0_2341 |
| `autre` | défaut certain qui n'entre dans aucun type ci-dessus | — |

Le type `a_classer` n'existe que pour les candidats : **aucun cadre ne doit rester `a_classer`** à la fin.

## 3. Règles communes (pour que tout le monde annote pareil)

1. **Un cadre par défaut.** Deux trous séparés = deux cadres. Une bavure continue sur un quart du bord =
   un seul cadre qui la couvre entièrement.
2. **Cadre serré** : il touche le défaut sur ses 4 côtés, avec au plus 2–3 pixels de marge. Ne pas
   englober toute la pièce.
3. **Défaut le long du bord** (bavure longue) : si elle fait plus d'un quart du tour, la découper en
   plusieurs cadres d'environ un quart de tour chacun.
4. **Trou qui touche le bord** → `manque_matiere`. Trou entièrement dans la surface → `trou`.
5. **En cas d'hésitation entre deux types**, choisir `autre` et noter le nom de l'image dans le fichier
   partagé des cas douteux. Ne pas inventer de nouveau type sans accord.
6. **Rien de visible** sur une image étiquetée défectueuse : ne dessiner aucun cadre et noter le nom de
   l'image dans les cas douteux. C'est possible : voir `cast_def_0_150` dans `rapport/defauts_rates/`.
7. **Ignorer** : les reflets, les ombres, les traces d'usinage circulaires régulières (pièce normale),
   le fond.
8. **Supprimer** tout cadre candidat qui ne correspond à aucun défaut, et **ajouter** les défauts que
   les candidats ont oubliés (les petits trous sont souvent ratés).
9. **Relecture** : une deuxième personne relit 10 % des images au hasard. Si plus d'une image sur dix est
   corrigée, on discute des règles en équipe avant de continuer.

## 4. Outil : Roboflow (le plus simple, en ligne)

1. Créer un projet **Object Detection** et y ajouter les classes : `trou`, `manque_matiere`, `bavure`,
   `fissure`, `autre` et `a_classer` (cette dernière seulement pour les candidats).
2. **Upload** : glisser le dossier `data/yolo_det_candidats/` en entier (images + `labels/` + `data.yaml`).
   Roboflow reconnaît le format YOLO et affiche les cadres candidats.
3. Pour chaque image : déplacer et redimensionner les cadres, supprimer les faux, ajouter les oubliés,
   **choisir le type** de chaque cadre.
4. **Export** : *Generate* → *Export* → format **YOLOv8 / YOLO11** (ZIP). Ne pas ajouter
   d'augmentation ni de redimensionnement dans Roboflow (*Preprocessing : none*).

## 5. Outil : Label Studio (sur le PC, hors ligne)

1. Installation dans un environnement **séparé** du projet (évite les conflits de versions) :
   `python -m venv ls-env ; .\ls-env\Scripts\Activate.ps1 ; pip install label-studio`.
2. Lancer avec l'accès aux fichiers locaux :
   ```powershell
   $env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
   $env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "C:\Users\embor\Projets\Ia-Optimisation\data\yolo_det_candidats"
   label-studio start
   ```
3. Nouveau projet → *Labeling Setup* → *Code* : coller le contenu de `label_studio_config.xml`.
4. *Settings → Cloud Storage → Add Source Storage → Local files*, chemin absolu de
   `data\yolo_det_candidats`, puis **Import** du fichier `label_studio_tasks.json` : les cadres candidats
   apparaissent comme « prédictions » à accepter ou corriger.
5. Annoter (mêmes règles), puis *Export* → **YOLO** (ZIP avec `images/`, `labels/`, `classes.txt`).

## 6. Réimport et entraînement

Page **7 · Annotation assistée** :
1. **Importer** le ZIP exporté. Les images du test officiel vont en `test/`, les autres en `train/` et
   `val/` (85 % / 15 %), dans `data/yolo_det/`.
2. **Lancer l'entraînement** (YOLO11n détection, GPU si disponible, quelques minutes).
3. Lire **mAP50**, **mAP50-95** et le **rappel par type** sur les images de test annotées à la main.
   - mAP50 : qualité des cadres quand un recouvrement de 50 % avec le cadre humain suffit (1 = parfait).
   - mAP50-95 : même chose, mais plus exigeant sur la précision des contours.
   - Rappel par type : part des défauts de ce type que le modèle retrouve.

Les cadres, le type et la confiance s'affichent ensuite dans **5 · Prédiction**, et le type dominant dans
**6 · Tri d'un lot**.
