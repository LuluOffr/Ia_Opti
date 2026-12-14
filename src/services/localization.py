"""Cadres autour des zones suspectes, à partir d'une carte de chaleur (Grad-CAM ou carte d'anomalie).

Méthode, sans aucune annotation :
1. seuillage : on garde les pixels dont la valeur dépasse `ratio` × le maximum de la carte (ex. 50 %) ;
2. composantes connexes : chaque « tache » de pixels voisins devient une zone ;
3. cadre englobant de chaque zone ; les zones trop petites (< `min_area` de l'image) sont ignorées.

Ces cadres montrent où le modèle « regarde » : ce n'est PAS une vérité terrain, et aucun score de
localisation n'est calculé (le dataset n'a pas d'annotations).
"""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class Box:
    x0: int
    y0: int
    x1: int  # exclus
    y1: int  # exclus
    score: float  # valeur maximale de la carte dans la zone (0-1 pour Grad-CAM)
    area: int  # nombre de pixels de la zone (pas du cadre)
    label: str = ""

    def scaled(self, sx: float, sy: float) -> "Box":
        return Box(round(self.x0 * sx), round(self.y0 * sy), round(self.x1 * sx), round(self.y1 * sy),
                   self.score, round(self.area * sx * sy), self.label)

    def as_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "score": self.score,
                "area": self.area, "label": self.label}


def heatmap_boxes(heatmap: np.ndarray, ratio: float = 0.5, min_area: float = 0.01,
                  absolute_threshold: float | None = None) -> list[Box]:
    """Carte (H, W) -> cadres triés du plus fort au plus faible.

    `ratio` : seuil relatif au maximum de la carte (Grad-CAM, toujours normalisé entre 0 et 1).
    `absolute_threshold` : seuil absolu en plus (carte d'anomalie PatchCore, dont l'échelle est fixe :
    une pièce sans anomalie ne doit pas produire de cadre simplement parce que sa carte a un maximum).
    Si les deux sont donnés, le plus exigeant s'applique : max(absolu, ratio × maximum).
    `min_area` : surface minimale d'une zone, en part de l'image (0,01 = 1 %).
    """
    from scipy import ndimage

    heatmap = np.asarray(heatmap, dtype=np.float32)
    peak = float(heatmap.max()) if heatmap.size else 0.0
    threshold = ratio * peak if absolute_threshold is None else max(absolute_threshold, ratio * peak)
    if peak <= 0 or peak < threshold:
        return []
    mask = heatmap >= threshold
    labels, count = ndimage.label(mask)
    if count == 0:
        return []
    min_pixels = min_area * heatmap.size
    boxes = []
    for index, region in enumerate(ndimage.find_objects(labels), 1):
        zone = labels[region] == index
        area = int(zone.sum())
        if area < min_pixels:
            continue
        rows, cols = region
        boxes.append(Box(cols.start, rows.start, cols.stop, rows.stop, float(heatmap[region][zone].max()), area))
    return sorted(boxes, key=lambda b: b.score, reverse=True)


def draw_boxes(image: np.ndarray, boxes: list[Box], color=(255, 40, 40), width: int = 2,
               show_score: bool = True) -> np.ndarray:
    """Dessine les cadres (et leur étiquette éventuelle) sur une copie de l'image RGB uint8."""
    canvas = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for box in boxes:
        draw.rectangle((box.x0, box.y0, box.x1 - 1, box.y1 - 1), outline=color, width=width)
        text = " ".join(t for t in (box.label, f"{box.score:.2f}" if show_score else "") if t)
        if text:
            left, top, right, bottom = draw.textbbox((0, 0), text)
            y = max(0, box.y0 - (bottom - top) - 4)
            draw.rectangle((box.x0, y, box.x0 + right - left + 4, y + bottom - top + 4), fill=color)
            draw.text((box.x0 + 2, y + 1), text, fill=(255, 255, 255))
    return np.asarray(canvas)
