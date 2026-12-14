"""Calcul de P(défaut) et décision, pour une image ou un lot, modèles Keras ou YOLO.

Ce module est utilisé par l'entraînement (seuil sur la validation), l'évaluation
(jeu de test), la page Prédiction et la page Tri d'un lot : toutes passent par
`p_defect_for_sources`, donc par exactement le même prétraitement.
"""
import time

import numpy as np

from src.repositories.artifacts import ModelBundle, crop_from_metadata
from src.schemas import Inspection
from src.services.decision import decide, decide_many, doubt_factor
from src.services.imaging import load_rgb, load_uint8, to_model_input

BATCH_SIZE = 32


# ---------- Keras ----------
def keras_p_defect(model, images_uint8: np.ndarray, architecture: str, defect_index: int,
                   batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Images déjà redimensionnées (N, 224, 224, 3) uint8 -> P(défaut) pour chacune."""
    from src.services.architectures import keras_preprocess

    preprocess = keras_preprocess(architecture)
    scores = []
    for start in range(0, len(images_uint8), batch_size):
        batch = to_model_input(images_uint8[start:start + batch_size], preprocess)
        scores.append(np.asarray(model(batch, training=False))[:, defect_index])
    return np.concatenate(scores) if scores else np.zeros(0)


# ---------- YOLO ----------
def yolo_p_defect(model, images_rgb: list, defect_index: int, image_size: int,
                  batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Images PIL RGB (taille d'origine) -> P(défaut). Ultralytics fait son propre redimensionnement,
    identique à l'entraînement et à l'évaluation car on lui donne toujours des images PIL."""
    from src.services.architectures import yolo_device

    device = yolo_device()
    scores = []
    for start in range(0, len(images_rgb), batch_size):
        results = model.predict(images_rgb[start:start + batch_size], imgsz=image_size,
                                device=device, verbose=False)
        scores.extend(float(r.probs.data[defect_index]) for r in results)
    return np.asarray(scores, dtype=float)


# ---------- commun ----------
def inference_device(bundle: ModelBundle) -> str:
    """Appareil qui calcule les prédictions (affiché à côté du débit)."""
    if bundle.is_patchcore:
        from src.services.patchcore import device_name

        return device_name(bundle.model.device)
    if not bundle.is_yolo:
        return "CPU"  # TensorFlow n'utilise pas le GPU sous Windows natif
    from src.services.architectures import device_label, yolo_device

    return device_label(yolo_device())


def p_defect_for_sources(bundle: ModelBundle, sources: list, apply_crop: bool = True,
                         batch_size: int = BATCH_SIZE) -> np.ndarray:
    """Chemins ou fichiers uploadés -> P(défaut). Chargement par paquets pour limiter la mémoire.

    `apply_crop=False` pour les images de data/prepared, déjà recadrées à la préparation.
    """
    metadata = bundle.metadata
    crop = crop_from_metadata(metadata) if apply_crop else None
    defect_index = metadata["defect_index"]
    scores = []
    for start in range(0, len(sources), batch_size):
        chunk = sources[start:start + batch_size]
        if bundle.is_yolo:
            images = [load_rgb(s, crop) for s in chunk]
            scores.append(yolo_p_defect(bundle.model, images, defect_index, metadata["image_size"][0], batch_size))
        elif bundle.is_patchcore:
            from src.services.patchcore import patchcore_p_defect

            images = np.stack([load_uint8(s, crop, tuple(metadata["image_size"]), metadata["interpolation"])
                               for s in chunk])
            scores.append(patchcore_p_defect(bundle, images))
        else:
            images = np.stack([load_uint8(s, crop, tuple(metadata["image_size"]), metadata["interpolation"])
                               for s in chunk])
            scores.append(keras_p_defect(bundle.model, images, metadata["architecture"], defect_index, batch_size))
    return np.concatenate(scores) if scores else np.zeros(0)


def inspect_image(bundle: ModelBundle, source, threshold: float | None = None,
                  factor: float | None = None) -> Inspection:
    p = float(p_defect_for_sources(bundle, [source])[0])
    threshold = bundle.metadata["threshold"] if threshold is None else threshold
    factor = doubt_factor(bundle.metadata) if factor is None else factor
    return Inspection(p, decide(p, threshold, factor))


def inspect_batch(bundle: ModelBundle, sources: list, threshold: float, factor: float) -> dict:
    """Tri d'un lot : P(défaut), décisions et débit (chargement des images compris)."""
    start = time.perf_counter()
    scores = p_defect_for_sources(bundle, sources)
    duration = time.perf_counter() - start
    return {"p_defect": scores, "decisions": decide_many(scores, threshold, factor), "seconds": duration,
            "throughput": len(sources) / duration if duration > 0 else float("nan")}
