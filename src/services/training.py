"""Entraînement des modèles Keras (VGG16, ResNet50, MobileNetV2) par transfert d'apprentissage.

Étapes :
1. chargement des images train / val en mémoire (chaîne unique de src/services/imaging.py) ;
2. phase 1 : réseau pré-entraîné gelé, seule la tête (Dense) apprend ;
3. phase 2 optionnelle (fine-tuning) : dégel du dernier bloc, learning rate 1e-5 ;
4. calcul du seuil de tri sur la validation, puis enregistrement du modèle et des métadonnées.
"""
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import IMAGE_SIZE, INTERPOLATION, SEED
from src.repositories.artifacts import new_model_path, save_metadata
from src.repositories.workspace import load_prepared
from src.schemas import TrainingConfig
from src.services.architectures import keras_backbone, keras_preprocess, keras_spec
from src.services.decision import recall_threshold
from src.services.imaging import load_uint8_batch, to_model_input
from src.services.prediction import keras_p_defect
from src.services.preprocessing import list_prepared
from src.services.training_seeds import seed_fields

BATCH_SIZE = 32
PREPROCESSING_DESCRIPTION = ("PIL RGB -> redimensionnement PIL bilinéaire 224x224 -> float32 "
                             "-> preprocess_input de l'architecture")

ProgressCallback = Callable[[int, int, dict], None]
StatusCallback = Callable[[str], None]


def build_augmentation(seed: int = SEED) -> keras.Sequential:
    """Roues vues de dessus, à peu près symétriques : rotation libre et retournements (cf. notebook)."""
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=seed),
        layers.RandomRotation(0.5, fill_mode="reflect", seed=seed),
        layers.RandomZoom(0.10, fill_mode="reflect", seed=seed),
        layers.RandomContrast(0.10, seed=seed),
        layers.RandomBrightness(0.10, value_range=(0, 255), seed=seed),
    ], name="augmentation")


class ImageBatches(keras.utils.PyDataset):
    """Lots d'images prêtes pour le réseau. L'augmentation (si fournie) est faite AVANT preprocess_input."""

    def __init__(self, images: np.ndarray, targets: np.ndarray, preprocess, augmentation=None,
                 shuffle: bool = False, seed: int = SEED):
        super().__init__()
        self.images, self.targets, self.preprocess = images, targets, preprocess
        self.augmentation, self.shuffle = augmentation, shuffle
        self.order = np.arange(len(images))
        self.random = np.random.default_rng(seed)  # ordre des lots
        if shuffle:
            self.random.shuffle(self.order)

    def __len__(self) -> int:
        return math.ceil(len(self.images) / BATCH_SIZE)

    def __getitem__(self, index: int):
        idx = self.order[index * BATCH_SIZE:(index + 1) * BATCH_SIZE]
        batch = self.images[idx]
        if self.augmentation is not None:
            batch = np.clip(np.asarray(self.augmentation(batch, training=True)), 0, 255)
        return to_model_input(batch, self.preprocess), self.targets[idx]

    def on_epoch_end(self) -> None:
        if self.shuffle:
            self.random.shuffle(self.order)


def build_model(architecture: str, num_classes: int) -> tuple[keras.Model, keras.Model]:
    base = keras_backbone(architecture)(weights="imagenet", include_top=False, input_shape=(*IMAGE_SIZE, 3))
    base.trainable = False
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="image")
    x = base(inputs, training=False)  # BatchNorm toujours en mode inférence, même au fine-tuning
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name=f"controle_qualite_{architecture.lower()}"), base


def class_weights(labels: np.ndarray, num_classes: int) -> dict[int, float]:
    """Poids inversement proportionnels à l'effectif : compense le déséquilibre OK / défaut."""
    counts = np.bincount(labels, minlength=num_classes)
    return {i: float(len(labels) / (num_classes * c)) for i, c in enumerate(counts) if c}


def _fit(model, train, validation, epochs, weights, epoch_offset, total_epochs, progress):
    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2),
    ]
    if progress:
        class Progress(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                progress(epoch_offset + epoch + 1, total_epochs, {k: float(v) for k, v in (logs or {}).items()
                                                                    if k != "learning_rate"})
        callbacks.append(Progress())
    history = model.fit(train, validation_data=validation, epochs=epochs, class_weight=weights,
                        callbacks=callbacks, verbose=0)
    return {k: [float(v) for v in values] for k, values in history.history.items() if k != "learning_rate"}


def train_keras_model(config: TrainingConfig, progress: ProgressCallback | None = None,
                      status: StatusCallback | None = None) -> Path:
    status = status or (lambda _message: None)
    spec = keras_spec(config.architecture)
    manifest = load_prepared()
    if manifest is None:
        raise ValueError("Aucun jeu de données préparé. Créez d’abord le split.")

    train_paths, train_labels, classes = list_prepared("train")
    val_paths, val_labels, val_classes = list_prepared("val")
    if classes != val_classes:
        raise ValueError("Les classes présentes dans train et validation ne correspondent pas.")
    if len(classes) != 2:
        raise ValueError("Le contrôle qualité attend exactement 2 classes (défaut / conforme).")
    if config.defect_class not in classes:
        raise ValueError(f"Classe défaut inconnue : {config.defect_class}")
    defect_index = classes.index(config.defect_class)

    keras.backend.clear_session()
    keras.utils.set_random_seed(config.seed)  # initialisation de la tête (Python, NumPy, TensorFlow)
    started = time.perf_counter()
    status(f"Chargement de {len(train_paths) + len(val_paths)} images en mémoire…")
    train_images, val_images = load_uint8_batch(train_paths), load_uint8_batch(val_paths)
    y_train, y_val = np.asarray(train_labels), np.asarray(val_labels)
    preprocess = keras_preprocess(config.architecture)
    train = ImageBatches(train_images, keras.utils.to_categorical(y_train, 2), preprocess,
                         build_augmentation(config.seed), shuffle=True, seed=config.seed)
    validation = ImageBatches(val_images, keras.utils.to_categorical(y_val, 2), preprocess)
    weights = class_weights(y_train, 2)

    status("Chargement des poids ImageNet…")
    model, base = build_model(config.architecture, 2)
    metrics = ["accuracy"]
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=metrics)

    total_epochs = config.epochs + (config.fine_tune_epochs if config.fine_tune else 0)
    status("Phase 1 : apprentissage de la tête (réseau pré-entraîné gelé)…")
    fit_started = time.perf_counter()
    history = _fit(model, train, validation, config.epochs, weights, 0, total_epochs, progress)
    head_epochs = len(history["loss"])

    if config.fine_tune and config.fine_tune_epochs > 0:
        status("Phase 2 : fine-tuning du dernier bloc (learning rate 1e-5)…")
        base.trainable = True
        for layer in base.layers:
            layer.trainable = layer.name.startswith(spec.last_block)
        model.compile(optimizer=keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=metrics)
        fine = _fit(model, train, validation, config.fine_tune_epochs, weights, head_epochs, total_epochs, progress)
        history = {k: history.get(k, []) + fine.get(k, []) for k in history.keys() | fine.keys()}
    training_seconds = time.perf_counter() - fit_started

    status("Calcul du seuil de tri sur la validation…")
    p_val = keras_p_defect(model, val_images, config.architecture, defect_index)
    is_defect_val = y_val == defect_index
    threshold = recall_threshold(p_val, is_defect_val, config.target_recall)
    val_recall = float((p_val[is_defect_val] >= threshold).mean()) if is_defect_val.any() else float("nan")

    trained_at = datetime.now()
    model_path = new_model_path(f"{config.architecture.lower()}_{trained_at:%Y%m%d_%H%M%S}")
    # Modèle d'inférence sans état de l'optimiseur : mêmes poids, fichier plus léger.
    keras.Model(model.inputs, model.outputs, name=model.name).save(model_path)

    counts = np.bincount(y_train, minlength=2)
    save_metadata(model_path, {
        "name": model_path.stem, "format": "keras", "architecture": config.architecture,
        "classes": classes, "defect_class": config.defect_class, "defect_index": defect_index,
        "crop": manifest.get("crop"), "image_size": list(IMAGE_SIZE), "interpolation": INTERPOLATION,
        "preprocessing": PREPROCESSING_DESCRIPTION,
        "dataset_id": manifest["dataset_id"], "test_fingerprint": manifest["test_fingerprint"],
        "val_fingerprint": manifest["val_fingerprint"], **seed_fields(config, manifest), "trained_at": trained_at.isoformat(timespec="seconds"),
        "train_images": int(len(y_train)), "train_per_class": {c: int(n) for c, n in zip(classes, counts)},
        "val_images": int(len(y_val)), "max_per_class": manifest.get("max_per_class"),
        "epochs_requested": config.epochs, "epochs_run": len(history["loss"]),
        "fine_tune": config.fine_tune, "fine_tune_epochs": config.fine_tune_epochs if config.fine_tune else 0,
        "class_weight": {classes[i]: w for i, w in weights.items()},
        "threshold": threshold, "doubt_factor": config.doubt_factor, "target_recall": config.target_recall,
        "val_recall_at_threshold": val_recall,
        "training_seconds": round(training_seconds, 1), "training_device": "CPU",
        "total_seconds": round(time.perf_counter() - started, 1),
        "backbone_layer": base.name, "gradcam_layer": spec.gradcam_layer,
        "versions": {"tensorflow": tf.__version__, "keras": keras.__version__},
        "history": history,
    })
    return model_path
