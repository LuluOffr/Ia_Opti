"""Comparaison des cadres Grad-CAM (ResNet50) et PatchCore sur les mêmes images -> rapport/localisation/.

    .\\.venv\\Scripts\\python.exe -m tests.compare_localization

Réglages par défaut de l'app : Grad-CAM 50 % du maximum, zones ≥ 1 % ; PatchCore 85 % du maximum et au-dessus
du niveau du seuil de tri, zones ≥ 0,2 %. Comparaison QUALITATIVE : aucun cadre de référence n'existe.
"""
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

from src.config import PREPARED_DIR, ROOT_DIR  # noqa: E402
from src.repositories.artifacts import list_models, load_metadata, load_model_bundle  # noqa: E402
from src.services.gradcam import gradcam, overlay  # noqa: E402
from src.services.localization import draw_boxes, heatmap_boxes  # noqa: E402
from src.services.patchcore import PATCHCORE_BOX_RATIO, anomaly_map, map_overlay  # noqa: E402

IMAGES = [  # défauts de types différents + une bonne pièce
    ("def_front/cast_def_0_1059.png", "défaut (image d'exemple de l'app)"),
    ("def_front/new__0_7229.png", "trou (soufflure)"),
    ("def_front/cast_def_0_1499.png", "trous"),
    ("def_front/cast_def_0_3388.png", "bavures"),
    ("def_front/cast_def_0_5251.png", "fissure"),
    ("ok_front/cast_ok_0_10.png", "bonne pièce"),
]


def latest(fmt: str, architecture: str | None = None):
    for path in list_models():
        meta = load_metadata(path) or {}
        if meta.get("format") == fmt and (architecture is None or meta.get("architecture") == architecture) \
                and meta.get("train_seed", meta.get("seed")) == 42:
            return load_model_bundle(path)
    raise ValueError(f"Aucun modèle {fmt} {architecture or ''}")


def main() -> int:
    keras_bundle = latest("keras", "ResNet50")
    patch = latest("patchcore")
    raw_threshold = patch.metadata["raw_threshold"]
    out = ROOT_DIR / "rapport" / "localisation"
    out.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(4 * len(IMAGES), 14.5))
    for col, (name, kind) in enumerate(IMAGES):
        source = PREPARED_DIR / "test" / name
        image, heat, p_k = gradcam(keras_bundle, source)
        boxes_k = heatmap_boxes(heat, ratio=0.5, min_area=0.01)
        _, raw, _, p_p = anomaly_map(patch, source)
        boxes_p = heatmap_boxes(raw, ratio=PATCHCORE_BOX_RATIO / 100, absolute_threshold=raw_threshold, min_area=0.002)
        panels = [(image, f"{name.split('/')[1]}\n{kind}"),
                  (draw_boxes(overlay(image, heat), boxes_k, show_score=False),
                   f"Grad-CAM ResNet50 : P = {p_k:.3f}\n{len(boxes_k)} cadre(s)"),
                  (draw_boxes(map_overlay(image, raw, raw_threshold), boxes_p, show_score=False),
                   f"PatchCore : P = {p_p:.3f}\n{len(boxes_p)} cadre(s)")]
        for row, (picture, title) in enumerate(panels):
            axis = figure.add_subplot(3, len(IMAGES), row * len(IMAGES) + col + 1)
            axis.imshow(picture)
            axis.set_title(title, fontsize=10)
            axis.axis("off")
    figure.suptitle("Cadres automatiques sur les mêmes images : Grad-CAM (ResNet50, ligne 2) et carte d'anomalie "
                    "PatchCore (ligne 3)", fontsize=14)
    figure.text(0.5, 0.012, "Grad-CAM : grille 7×7, zones grossières, normalisée par image (une bonne pièce a aussi "
                            "une zone « chaude »). PatchCore : grille 28×28, échelle fixe (rouge = 2 × le niveau du "
                            "seuil de tri), pas de cadre si la pièce est sous le seuil. Comparaison qualitative : "
                            "aucun cadre de référence n'existe.", ha="center", fontsize=9, wrap=True)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.04, wspace=0.04, hspace=0.28)
    path = out / "gradcam_vs_patchcore.png"
    figure.savefig(path, dpi=90)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
