"""Pré-annotation : cadres CANDIDATS sur des images def_front, à corriger par l'équipe.

    .\\.venv\\Scripts\\python.exe -m tests.preannotate [--train 200] [--test 50] [--source patchcore|gradcam]

Sortie : data/yolo_det_candidats/
    images/{train,test}/*.png          copies des images (300×300, résolution d'origine)
    labels/{train,test}/*.txt          cadres candidats au format YOLO (classe « a_classer »)
    data.yaml, classes.txt             noms des classes (Roboflow / Label Studio)
    coco_train.json, coco_test.json    mêmes cadres au format COCO
    label_studio_tasks.json            tâches Label Studio avec les cadres en « prédictions »
    label_studio_config.xml            configuration d'étiquetage à coller dans Label Studio
    split.json                         noms des images train / test (le test vient du test officiel)
    apercu/*.png                       quelques images avec leurs cadres candidats

Les cadres viennent de la carte d'anomalie PatchCore (si un modèle PatchCore existe) sinon du Grad-CAM
d'un modèle Keras. Ce ne sont PAS des annotations : ils servent seulement à gagner du temps.
"""
import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import PREPARED_DIR, SEED
from src.repositories.artifacts import list_models, load_metadata, load_model_bundle
from src.services.detection import candidates_dir
from src.services.localization import Box, draw_boxes, heatmap_boxes

# Liste PROVISOIRE, à valider avec Émile (voir rapport/annotation/exemples_types_defauts.png).
DEFECT_TYPES = ["trou", "bavure", "manque_matiere", "fissure", "autre"]
CANDIDATE_LABEL = "a_classer"
CLASSES = [*DEFECT_TYPES, CANDIDATE_LABEL]


def pick_model(source: str):
    """PatchCore le plus récent, sinon un modèle Keras (ResNet50 de préférence) pour le Grad-CAM."""
    formats = {"patchcore": ["patchcore"], "gradcam": ["keras"], "auto": ["patchcore", "keras"]}[source]
    candidates = [(p, load_metadata(p) or {}) for p in list_models()]  # du plus récent au plus ancien
    for fmt in formats:
        matching = [p for p, meta in candidates if meta.get("format") == fmt]
        preferred = [p for p in matching if (load_metadata(p) or {}).get("architecture") == "ResNet50"]
        if matching:
            return load_model_bundle((preferred or matching)[0])
    raise ValueError("Aucun modèle PatchCore ni Keras disponible pour proposer des cadres.")


def candidate_boxes(bundle, path: Path) -> tuple[list[Box], float]:
    """Cadres en pixels de l'image d'origine + P(défaut) du modèle."""
    with Image.open(path) as image:
        width, height = image.size
    if bundle.metadata["format"] == "patchcore":
        from src.services.patchcore import PATCHCORE_BOX_RATIO, anomaly_map

        image, raw, _, p = anomaly_map(bundle, path)
        boxes = heatmap_boxes(raw, ratio=PATCHCORE_BOX_RATIO / 100,
                              absolute_threshold=bundle.metadata["raw_threshold"], min_area=0.002)
    else:
        from src.services.gradcam import gradcam

        image, heat, p = gradcam(bundle, path)
        boxes = heatmap_boxes(heat, ratio=0.5, min_area=0.01)
    sx, sy = width / image.shape[1], height / image.shape[0]
    return [Box(**{**b.scaled(sx, sy).as_dict(), "label": CANDIDATE_LABEL}) for b in boxes[:5]], p


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=200, help="images def_front d'entraînement")
    parser.add_argument("--test", type=int, default=50, help="images def_front de test (test officiel)")
    parser.add_argument("--negatives", type=int, default=10,
                        help="images ok_front ajoutées à chaque jeu (sans défaut : aucun cadre attendu)")
    parser.add_argument("--source", choices=["auto", "patchcore", "gradcam"], default="auto")
    args = parser.parse_args()

    bundle = pick_model(args.source)
    print(f"Cadres candidats : {bundle.metadata['architecture']} ({bundle.path.name})")
    rng = random.Random(SEED)
    chosen = {}
    for split, n_def, folder in (("train", args.train, "train"), ("test", args.test, "test")):
        defects = sorted((PREPARED_DIR / folder / "def_front").glob("*.png"))
        goods = sorted((PREPARED_DIR / folder / "ok_front").glob("*.png"))
        chosen[split] = rng.sample(defects, min(n_def, len(defects))) + rng.sample(goods, min(args.negatives, len(goods)))

    out = candidates_dir()
    if out.exists():
        shutil.rmtree(out)  # dossier généré, entièrement reproductible
    (out / "apercu").mkdir(parents=True)
    ls_tasks, split_names = [], {}
    for split, paths in chosen.items():
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        coco = {"images": [], "annotations": [], "categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)],
                "info": {"description": "Cadres CANDIDATS automatiques — à corriger, ce n'est pas la vérité."}}
        split_names[split] = [p.stem for p in paths]
        for image_id, path in enumerate(paths, 1):
            shutil.copy2(path, out / "images" / split / path.name)
            with Image.open(path) as image:
                width, height = image.size
            boxes, p = candidate_boxes(bundle, path) if path.parent.name == "def_front" else ([], None)
            lines = []
            for box in boxes:
                cx, cy = (box.x0 + box.x1) / 2 / width, (box.y0 + box.y1) / 2 / height
                lines.append(f"{CLASSES.index(CANDIDATE_LABEL)} {cx:.6f} {cy:.6f} "
                             f"{(box.x1 - box.x0) / width:.6f} {(box.y1 - box.y0) / height:.6f}")
            (out / "labels" / split / f"{path.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                                      encoding="utf-8")
            coco["images"].append({"id": image_id, "file_name": f"images/{split}/{path.name}",
                                   "width": width, "height": height})
            results = []
            for box in boxes:
                coco["annotations"].append({
                    "id": len(coco["annotations"]) + 1, "image_id": image_id,
                    "category_id": CLASSES.index(CANDIDATE_LABEL),
                    "bbox": [box.x0, box.y0, box.x1 - box.x0, box.y1 - box.y0],
                    "area": (box.x1 - box.x0) * (box.y1 - box.y0), "iscrowd": 0, "score": round(box.score, 4)})
                results.append({"from_name": "type", "to_name": "image", "type": "rectanglelabels",
                                "original_width": width, "original_height": height,
                                "value": {"x": 100 * box.x0 / width, "y": 100 * box.y0 / height,
                                          "width": 100 * (box.x1 - box.x0) / width,
                                          "height": 100 * (box.y1 - box.y0) / height,
                                          "rectanglelabels": [CANDIDATE_LABEL]}})
            ls_tasks.append({"data": {"image": f"/data/local-files/?d=images/{split}/{path.name}",
                                      "split": split, "classe_kaggle": path.parent.name},
                             "predictions": [{"model_version": f"candidats_{bundle.metadata['architecture']}",
                                              "result": results}]})
            if split == "test" and image_id <= 8 and boxes:
                preview = draw_boxes(np.asarray(Image.open(path).convert("RGB")), boxes, show_score=False)
                Image.fromarray(preview).save(out / "apercu" / f"{path.stem}.png")
        (out / f"coco_{split}.json").write_text(json.dumps(coco, indent=1, ensure_ascii=False), encoding="utf-8")
        n_boxes = len(coco["annotations"])
        print(f"{split} : {len(paths)} images, {n_boxes} cadres candidats")

    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    (out / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/train\ntest: images/test\nnames:\n"
                                   + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    (out / "split.json").write_text(json.dumps({**split_names, "source_model": bundle.path.name}, indent=1),
                                    encoding="utf-8")
    (out / "label_studio_tasks.json").write_text(json.dumps(ls_tasks, indent=1, ensure_ascii=False), encoding="utf-8")
    labels = "\n".join(f'    <Label value="{n}"/>' for n in CLASSES)
    (out / "label_studio_config.xml").write_text(
        f'<View>\n  <Image name="image" value="$image" zoom="true"/>\n'
        f'  <RectangleLabels name="type" toName="image">\n{labels}\n  </RectangleLabels>\n</View>\n', encoding="utf-8")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
