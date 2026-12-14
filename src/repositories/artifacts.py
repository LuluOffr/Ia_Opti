from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import ARTIFACTS_DIR
from src.repositories.workspace import read_json, write_json
from src.schemas import CropConfig, model_evaluation_path, model_metadata_path

MODEL_SUFFIXES = (".keras", ".pt")  # Keras (VGG16, ResNet50, MobileNetV2) et Ultralytics YOLO


@dataclass
class ModelBundle:
    model: Any
    metadata: dict[str, Any]
    path: Path

    @property
    def is_yolo(self) -> bool:
        return self.metadata.get("format") == "yolo"

    @property
    def is_patchcore(self) -> bool:
        return self.metadata.get("format") == "patchcore"


def new_model_path(name: str, suffix: str = ".keras") -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS_DIR / f"{name}{suffix}"


def save_metadata(model_path: Path, metadata: dict[str, Any]) -> None:
    """Écrit en dernier : un modèle sans métadonnées n'est pas proposé à l'utilisateur."""
    write_json(model_metadata_path(model_path), metadata)


def load_metadata(model_path: Path) -> dict[str, Any] | None:
    return read_json(model_metadata_path(model_path))


def list_models() -> list[Path]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    complete = (p for p in ARTIFACTS_DIR.iterdir()
                if p.suffix in MODEL_SUFFIXES and model_metadata_path(p).is_file())
    return sorted(complete, key=lambda p: p.stat().st_mtime, reverse=True)


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / 1e6


def load_model_bundle(path: Path) -> ModelBundle:
    metadata = load_metadata(path)
    if not path.is_file() or metadata is None:
        raise ValueError("Modèle ou fichier de métadonnées introuvable.")
    if metadata.get("format") == "patchcore":
        from src.services.patchcore import load_patchcore  # import tardif : PyTorch chargé seulement ici

        return ModelBundle(load_patchcore(path), metadata, path)
    if metadata.get("format") == "yolo":
        from ultralytics import YOLO  # import tardif : PyTorch n'est chargé qu'en cas de besoin

        return ModelBundle(YOLO(str(path), task="classify"), metadata, path)
    import tensorflow as tf  # import tardif : les pages sans modèle restent rapides

    return ModelBundle(tf.keras.models.load_model(path, compile=False), metadata, path)


def crop_from_metadata(metadata: dict[str, Any]) -> CropConfig | None:
    return CropConfig(**metadata["crop"]) if metadata.get("crop") else None


def save_evaluation(model_path: Path, result: dict[str, Any]) -> None:
    write_json(model_evaluation_path(model_path), result)


def load_evaluation(model_path: Path) -> dict[str, Any] | None:
    return read_json(model_evaluation_path(model_path))
