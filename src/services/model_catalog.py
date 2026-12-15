"""Catalogue des modèles pour les listes de choix (pages Contrôle d'une pièce et Tri d'un lot).

Règles, calculées à partir des métadonnées (un nouvel entraînement est pris en compte sans retoucher le code) :
- vue simple : un modèle par architecture, le plus récent entraîné sur le dataset complet, sinon le plus récent ;
- ordre : architecture conseillée en premier, puis ARCHITECTURE_ORDER, puis les autres par ordre alphabétique ;
- vue complète : tous les modèles, groupés par architecture, puis par taille de dataset et par seed.
"""
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RECOMMENDED_ARCHITECTURE = "ResNet50"
ARCHITECTURE_ORDER = ("ResNet50", "YOLO11n-cls", "MobileNetV2", "VGG16", "PatchCore")


@dataclass(frozen=True)
class ModelEntry:
    path: Path
    architecture: str
    full_dataset: bool
    train_images: int
    seed: int | None
    device: str
    trained_at: datetime | None

    @property
    def date(self) -> str:
        return f"{self.trained_at:%d/%m}" if self.trained_at else "date inconnue"

    @property
    def dataset(self) -> str:
        return "dataset complet" if self.full_dataset else f"{self.train_images} images"


def entry(path: Path, meta: dict) -> ModelEntry:
    try:
        trained_at = datetime.fromisoformat(meta["trained_at"])
    except (KeyError, TypeError, ValueError):
        trained_at = None
    device = str(meta.get("training_device") or "CPU").split(" ")[0]
    return ModelEntry(path=path, architecture=meta.get("architecture") or "Inconnue",
                      full_dataset=not meta.get("max_per_class"), train_images=int(meta.get("train_images") or 0),
                      seed=meta.get("train_seed", meta.get("seed")), device=device, trained_at=trained_at)


def _recency(e: ModelEntry) -> tuple:
    # trained_at (métadonnées) plutôt que la date du fichier, qui change dans un clone
    return (e.trained_at or datetime.min, e.path.stat().st_mtime if e.path.exists() else 0.0, e.path.name)


def _architecture_rank(architecture: str) -> tuple:
    if architecture == RECOMMENDED_ARCHITECTURE:
        return (0, 0, "")
    if architecture in ARCHITECTURE_ORDER:
        return (1, ARCHITECTURE_ORDER.index(architecture), "")
    return (2, 0, architecture.lower())


def default_models(entries: list[ModelEntry]) -> list[ModelEntry]:
    """Un modèle par architecture : le plus récent sur le dataset complet, à défaut le plus récent."""
    chosen = {}
    for e in entries:
        best = chosen.get(e.architecture)
        if best is None or (e.full_dataset, _recency(e)) > (best.full_dataset, _recency(best)):
            chosen[e.architecture] = e
    return sorted(chosen.values(), key=lambda e: _architecture_rank(e.architecture))


def all_models(entries: list[ModelEntry]) -> list[ModelEntry]:
    """Tous les modèles : par architecture, puis taille de dataset (complet en dernier), seed, appareil, date."""
    return sorted(entries, key=lambda e: (_architecture_rank(e.architecture), e.full_dataset, e.train_images,
                                          e.seed if isinstance(e.seed, int) else 10 ** 9, e.device, _recency(e)))


def short_label(e: ModelEntry) -> str:
    """Vue simple : « ResNet50 — dataset complet (15/12) », « PatchCore — CPU (14/12) »."""
    # PatchCore apprend toujours sur les pièces bonnes : l'appareil le distingue mieux que le dataset.
    detail = e.device if e.architecture == "PatchCore" else e.dataset
    return f"{e.architecture} — {detail} ({e.date})"


def long_labels(entries: list[ModelEntry]) -> dict[Path, str]:
    """Vue complète : « ResNet50 — 800 images, seed 2 », complété par l'appareil puis la date s'il le faut."""
    def base(e: ModelEntry) -> str:
        return f"{e.architecture} — {e.dataset}, seed {e.seed if e.seed is not None else '?'}"

    labels = {e.path: base(e) for e in entries}
    for extra in (lambda e: e.device, lambda e: e.date, lambda e: e.path.stem):
        counts = {}
        for label in labels.values():
            counts[label] = counts.get(label, 0) + 1
        duplicated = {label for label, n in counts.items() if n > 1}
        if not duplicated:
            break
        labels = {e.path: f"{labels[e.path]}, {extra(e)}" if labels[e.path] in duplicated else labels[e.path]
                  for e in entries}
    return labels
