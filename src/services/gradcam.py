"""Grad-CAM : quelles zones de l'image font monter P(défaut) ?

Principe : on regarde la dernière couche convolutive (une grille 7x7 ou 14x14 de
« détecteurs »), on mesure de combien chaque détecteur fait varier P(défaut)
(gradient), et on additionne les cartes pondérées. Résultat : une carte de chaleur
que l'on superpose à l'image. Disponible pour les modèles Keras uniquement.
"""
import numpy as np
from PIL import Image

from src.repositories.artifacts import ModelBundle, crop_from_metadata
from src.services.architectures import keras_preprocess
from src.services.imaging import load_uint8, to_model_input

HEAD_LAYERS = ("gap", "dense_256", "dropout", "predictions")


def gradcam(bundle: ModelBundle, source) -> tuple[np.ndarray, np.ndarray, float]:
    """Retourne (image 224x224 uint8, carte de chaleur 224x224 entre 0 et 1, P(défaut))."""
    import tensorflow as tf

    if bundle.metadata.get("format") != "keras":
        raise ValueError("Grad-CAM disponible seulement pour les modèles Keras.")
    model, metadata = bundle.model, bundle.metadata
    image = load_uint8(source, crop_from_metadata(metadata), tuple(metadata["image_size"]), metadata["interpolation"])
    x = to_model_input(image[None, ...], keras_preprocess(metadata["architecture"]))

    base = model.get_layer(metadata["backbone_layer"])
    features = tf.keras.Model(base.inputs, [base.get_layer(metadata["gradcam_layer"]).output, base.output])
    with tf.GradientTape() as tape:
        conv, h = features(x, training=False)
        for name in HEAD_LAYERS:
            h = model.get_layer(name)(h, training=False)
        p_defect = h[:, metadata["defect_index"]]
    gradients = tape.gradient(p_defect, conv)
    weights = tf.reduce_mean(gradients, axis=(1, 2))
    heatmap = tf.nn.relu(tf.reduce_sum(conv * weights[:, None, None, :], axis=-1))[0].numpy()
    heatmap = heatmap / (heatmap.max() + 1e-8)
    height, width = image.shape[:2]
    heatmap = np.asarray(Image.fromarray(np.uint8(255 * heatmap)).resize((width, height), Image.Resampling.BILINEAR),
                         dtype=np.float32) / 255
    return image, heatmap, float(p_defect[0])


def overlay(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superpose la carte (palette « jet » : bleu = rien, rouge = zone suspecte) à l'image."""
    from matplotlib import colormaps

    colored = colormaps["jet"](heatmap)[..., :3] * 255
    return np.uint8(np.clip((1 - alpha) * image + alpha * colored, 0, 255))
