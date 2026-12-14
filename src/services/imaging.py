"""Chaîne de prétraitement UNIQUE.

Toutes les images vues par un modèle Keras (entraînement, validation, évaluation,
prédiction, tri de lot, Grad-CAM) passent par ces fonctions :

    PIL -> RGB -> recadrage éventuel -> redimensionnement PIL bilinéaire 224x224
        -> float32 (0-255) -> preprocess_input propre à l'architecture

Seule l'augmentation (rotations, flips…) s'intercale avant preprocess_input, et
uniquement pendant l'entraînement.
"""
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from src.config import IMAGE_SIZE, INTERPOLATION
from src.schemas import CropConfig

_RESAMPLING = {"bilinear": Image.Resampling.BILINEAR, "nearest": Image.Resampling.NEAREST}


def crop_image(image: Image.Image, crop: CropConfig | None) -> Image.Image:
    if crop is None or crop.is_identity:
        return image
    width, height = image.size
    left, right = int(width * crop.gauche), int(width * (1 - crop.droite))
    top, bottom = int(height * crop.haut), int(height * (1 - crop.bas))
    if left >= right or top >= bottom:
        raise ValueError("Le recadrage sélectionné ne laisse aucune zone d’image.")
    return image.crop((left, top, right, bottom))


def load_rgb(source, crop: CropConfig | None = None) -> Image.Image:
    """Chemin ou fichier envoyé par Streamlit -> image PIL RGB (recadrée si demandé)."""
    if hasattr(source, "seek"):
        source.seek(0)
    with Image.open(source) as image:
        rgb = image.convert("RGB")
    return crop_image(rgb, crop)


def resize_uint8(image: Image.Image, size=IMAGE_SIZE, interpolation: str = INTERPOLATION) -> np.ndarray:
    height, width = size
    return np.asarray(image.resize((width, height), _RESAMPLING[interpolation]), dtype=np.uint8)


def load_uint8(source, crop: CropConfig | None = None, size=IMAGE_SIZE,
               interpolation: str = INTERPOLATION) -> np.ndarray:
    """Image redimensionnée, pixels 0-255 (H, W, 3) : forme stockée en mémoire et affichée."""
    return resize_uint8(load_rgb(source, crop), size, interpolation)


def load_uint8_batch(sources: list, crop: CropConfig | None = None, size=IMAGE_SIZE,
                     interpolation: str = INTERPOLATION) -> np.ndarray:
    if not sources:
        return np.zeros((0, *size, 3), dtype=np.uint8)
    return np.stack([load_uint8(s, crop, size, interpolation) for s in sources])


def to_model_input(batch_uint8, preprocess: Callable) -> np.ndarray:
    """(N, H, W, 3) 0-255 -> entrée du réseau. Copie : preprocess_input modifie parfois sur place."""
    return preprocess(np.array(batch_uint8, dtype=np.float32, copy=True))


def display_name(source) -> str:
    return getattr(source, "name", None) or Path(str(source)).name
