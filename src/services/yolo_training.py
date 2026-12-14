"""Entraînement de YOLO11n-cls (Ultralytics, PyTorch CPU) sur data/prepared.

Ultralytics lit directement data/prepared/{train,val}/<classe>. Il applique son propre
prétraitement (redimensionnement + recadrage centré à 224, normalisation) ; on lui
donne toujours des images PIL RGB, à l'entraînement comme en évaluation et en prédiction.
"""
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import PREPARED_DIR, YOLO_RUNS_DIR, YOLO_WEIGHTS_DIR
from src.repositories.artifacts import ModelBundle, new_model_path, save_metadata
from src.repositories.workspace import load_prepared
from src.schemas import TrainingConfig
from src.services.architectures import YOLO_ARCHITECTURE, YOLO_WEIGHTS, device_label, yolo_device
from src.services.decision import recall_threshold
from src.services.prediction import p_defect_for_sources
from src.services.preprocessing import list_prepared
from src.services.training_seeds import seed_fields

YOLO_IMAGE_SIZE = 224


def _epoch_logs(trainer) -> dict[str, float]:
    """Traduit les noms Ultralytics vers ceux de Keras pour réutiliser les mêmes courbes."""
    logs: dict[str, float] = {}
    for key, value in trainer.label_loss_items(trainer.tloss, prefix="train").items():
        if "loss" in key:
            logs["loss"] = float(value)
    for key, value in (trainer.metrics or {}).items():
        if key.endswith("accuracy_top1"):
            logs["val_accuracy"] = float(value)
        elif key.startswith("val/") and "loss" in key:
            logs["val_loss"] = float(value)
    return logs


def train_yolo_model(config: TrainingConfig, progress=None, status=None) -> Path:
    status = status or (lambda _message: None)
    manifest = load_prepared()
    if manifest is None:
        raise ValueError("Aucun jeu de données préparé. Créez d’abord le split.")
    train_paths, train_labels, classes = list_prepared("train")
    val_paths, val_labels, _ = list_prepared("val")
    if len(classes) != 2 or config.defect_class not in classes:
        raise ValueError("Le contrôle qualité attend 2 classes, dont la classe défaut choisie.")

    from ultralytics import YOLO

    YOLO_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    status("Chargement de YOLO11n-cls (téléchargement des poids au premier lancement)…")
    model = YOLO(str(YOLO_WEIGHTS_DIR / YOLO_WEIGHTS), task="classify")

    # on_fit_epoch_end est aussi appelé une dernière fois après l'entraînement (validation finale) :
    # on ne compte que les appels précédés d'un début d'époque.
    state = {"pending": False, "count": 0}
    history: dict[str, list[float]] = {}

    def on_epoch_start(_trainer):
        state["pending"] = True

    def on_epoch_end(trainer):
        if not state["pending"]:
            return
        state["pending"] = False
        state["count"] += 1
        logs = _epoch_logs(trainer)
        for key, value in logs.items():
            history.setdefault(key, []).append(value)
        if progress:
            progress(state["count"], config.epochs, logs)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_fit_epoch_end", on_epoch_end)

    trained_at = datetime.now()
    run_name = f"yolo11n-cls_{trained_at:%Y%m%d_%H%M%S}"
    device = yolo_device()
    status(f"Entraînement YOLO11n-cls sur {device_label(device)}…")
    started = time.perf_counter()
    # amp=False : pas de demi-précision (évite le téléchargement du modèle de test AMP d'Ultralytics).
    model.train(data=str(PREPARED_DIR), epochs=config.epochs, imgsz=YOLO_IMAGE_SIZE, batch=32,
                device=device, workers=0, seed=config.seed, deterministic=True, patience=4,
                project=str(YOLO_RUNS_DIR), name=run_name, exist_ok=True, plots=False,
                verbose=False, amp=False)
    training_seconds = time.perf_counter() - started
    best = Path(model.trainer.best)
    if not best.is_file():
        raise ValueError("Ultralytics n’a produit aucun modèle.")

    model_path = new_model_path(run_name, ".pt")
    shutil.copy2(best, model_path)
    names = YOLO(str(model_path), task="classify").names
    yolo_classes = [names[i] for i in sorted(names)]
    if yolo_classes != classes:
        raise ValueError(f"Ordre des classes inattendu chez Ultralytics : {yolo_classes}")
    defect_index = classes.index(config.defect_class)

    status("Calcul du seuil de tri sur la validation…")
    metadata = {
        "name": model_path.stem, "format": "yolo", "architecture": YOLO_ARCHITECTURE,
        "classes": classes, "defect_class": config.defect_class, "defect_index": defect_index,
        "crop": manifest.get("crop"), "image_size": [YOLO_IMAGE_SIZE, YOLO_IMAGE_SIZE],
        "interpolation": "ultralytics",
        "preprocessing": "PIL RGB -> prétraitement Ultralytics (redimensionnement + recadrage centré 224)",
    }
    bundle = ModelBundle(YOLO(str(model_path), task="classify"), metadata, model_path)
    p_val = p_defect_for_sources(bundle, val_paths, apply_crop=False)
    is_defect_val = np.asarray(val_labels) == defect_index
    threshold = recall_threshold(p_val, is_defect_val, config.target_recall)

    import torch
    import ultralytics

    counts = np.bincount(np.asarray(train_labels), minlength=2)
    save_metadata(model_path, {
        **metadata,
        "dataset_id": manifest["dataset_id"], "test_fingerprint": manifest["test_fingerprint"],
        "val_fingerprint": manifest["val_fingerprint"], **seed_fields(config, manifest), "trained_at": trained_at.isoformat(timespec="seconds"),
        "train_images": len(train_labels), "train_per_class": {c: int(n) for c, n in zip(classes, counts)},
        "val_images": len(val_labels), "max_per_class": manifest.get("max_per_class"),
        "epochs_requested": config.epochs, "epochs_run": state["count"],
        "fine_tune": False, "fine_tune_epochs": 0, "class_weight": None,
        "threshold": threshold, "doubt_factor": config.doubt_factor, "target_recall": config.target_recall,
        "val_recall_at_threshold": float((p_val[is_defect_val] >= threshold).mean()),
        "training_seconds": round(training_seconds, 1), "training_device": device_label(device),
        "total_seconds": round(time.perf_counter() - started, 1),
        "versions": {"ultralytics": ultralytics.__version__, "torch": torch.__version__},
        "history": history,
    })
    return model_path
