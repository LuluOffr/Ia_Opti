"""Seeds enregistrées avec chaque modèle (sans TensorFlow ni PyTorch : partagé par Keras et YOLO).

- split_seed  : tirage de la validation (et du test hors Kaggle) — toujours 42, jamais modifié ;
- sample_seed : tirage des « N images par classe » dans le train restant ;
- train_seed  : initialisation, augmentation, ordre des lots (« seed », nom historique).
"""
from src.config import SEED
from src.schemas import TrainingConfig


def seed_fields(config: TrainingConfig, manifest: dict) -> dict:
    split_seed = manifest.get("seed", SEED)
    return {"seed": config.seed, "train_seed": config.seed, "split_seed": split_seed,
            "sample_seed": manifest.get("sample_seed", split_seed)}
