"""Description des architectures proposées.

Chaque réseau Keras a SON PROPRE preprocess_input (normalisation attendue par ses
poids ImageNet) : il est enregistré via le nom d'architecture dans les métadonnées
et réutilisé à l'identique en évaluation et en prédiction.
"""
from dataclasses import dataclass

YOLO_ARCHITECTURE = "YOLO11n-cls"
YOLO_WEIGHTS = "yolo11n-cls.pt"


@dataclass(frozen=True)
class KerasSpec:
    module: str              # tensorflow.keras.applications.<module>
    constructor: str         # nom de la classe du réseau
    gradcam_layer: str       # dernière couche convolutive (carte de chaleur)
    last_block: tuple[str, ...]  # préfixes des couches dégelées lors du fine-tuning


KERAS_ARCHITECTURES = {
    "VGG16": KerasSpec("vgg16", "VGG16", "block5_conv3", ("block5_",)),
    "ResNet50": KerasSpec("resnet50", "ResNet50", "conv5_block3_out", ("conv5_",)),
    "MobileNetV2": KerasSpec("mobilenet_v2", "MobileNetV2", "out_relu", ("block_16_", "Conv_1", "out_relu")),
}
PATCHCORE_ARCHITECTURE = "PatchCore"  # détection d'anomalies, apprise sur les pièces bonnes uniquement
ALL_ARCHITECTURES = [*KERAS_ARCHITECTURES, YOLO_ARCHITECTURE, PATCHCORE_ARCHITECTURE]
CLASSIFIER_ARCHITECTURES = [*KERAS_ARCHITECTURES, YOLO_ARCHITECTURE]


def yolo_device() -> str:
    """« 0 » (premier GPU NVIDIA) si PyTorch CUDA est installé, sinon « cpu »."""
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    # TF32 (précision réduite des cartes NVIDIA récentes) ferait varier P(défaut) d'environ 1e-4 selon la
    # taille du lot : on le désactive pour qu'une image donne la même P(défaut) seule ou dans un lot.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return "0"


def device_label(device: str) -> str:
    if device == "cpu":
        return "CPU"
    import torch

    return f"GPU ({torch.cuda.get_device_name(int(device))})"


def keras_spec(architecture: str) -> KerasSpec:
    if architecture not in KERAS_ARCHITECTURES:
        raise ValueError(f"Architecture Keras inconnue : {architecture}")
    return KERAS_ARCHITECTURES[architecture]


def keras_backbone(architecture: str):
    import importlib

    spec = keras_spec(architecture)
    return getattr(importlib.import_module("tensorflow.keras.applications"), spec.constructor)


def keras_preprocess(architecture: str):
    import importlib

    spec = keras_spec(architecture)
    return importlib.import_module(f"tensorflow.keras.applications.{spec.module}").preprocess_input
