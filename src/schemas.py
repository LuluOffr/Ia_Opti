from dataclasses import asdict, dataclass
from pathlib import Path

ACCEPTED, REJECTED, HUMAN_CHECK = "ACCEPTÉ", "REJET", "CONTRÔLE HUMAIN"
DECISIONS = (ACCEPTED, REJECTED, HUMAN_CHECK)


@dataclass(frozen=True)
class CropConfig:
    haut: float = 0.0
    bas: float = 0.0
    gauche: float = 0.0
    droite: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @property
    def is_identity(self) -> bool:
        return not any(asdict(self).values())


@dataclass
class TrainingConfig:
    architecture: str
    epochs: int
    defect_class: str
    fine_tune: bool = False
    fine_tune_epochs: int = 5
    target_recall: float = 0.995
    doubt_factor: float = 2.0
    # Seed d'ENTRAÎNEMENT : initialisation de la tête, augmentation, ordre des lots.
    # Le tirage validation / test n'en dépend pas (toujours seed 42, à la préparation).
    seed: int = 42


@dataclass
class Inspection:
    """Résultat du contrôle d'une pièce."""
    p_defect: float
    decision: str


def model_metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(".json")


def model_evaluation_path(model_path: Path) -> Path:
    return model_path.with_suffix(".eval.json")
