"""État durable du parcours : il survit aux rafraîchissements du navigateur."""
import json
from pathlib import Path
from typing import Any

from src.config import PREPARED_DIR, PREPARED_MANIFEST, SOURCE_MANIFEST


def write_json(path: Path, content: dict[str, Any]) -> None:
    """Écriture atomique : un fichier partiellement écrit n'est jamais lu."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_source(summary: dict[str, Any]) -> None:
    write_json(SOURCE_MANIFEST, summary)


def load_source() -> dict[str, Any] | None:
    summary = read_json(SOURCE_MANIFEST)
    if summary is None or not Path(summary["root"]).is_dir():
        return None
    return summary


def save_prepared(manifest: dict[str, Any]) -> None:
    write_json(PREPARED_MANIFEST, manifest)


def clear_prepared() -> None:
    """Retire d'abord le manifeste : une préparation interrompue reste invalide."""
    PREPARED_MANIFEST.unlink(missing_ok=True)


def split_fingerprint(split: str) -> str:
    """Empreinte d'un jeu préparé : liste triée « classe/fichier:taille » des images, hachée (SHA-256).

    Deux préparations différentes (autre `dataset_id`) qui ont exactement les mêmes images de test
    ont la même empreinte de test : leurs modèles sont évalués sur les mêmes pièces, donc comparables.
    """
    import hashlib

    split_dir = PREPARED_DIR / split
    entries = sorted(f"{p.parent.name}/{p.name}:{p.stat().st_size}" for p in split_dir.glob("*/*.png"))
    if not entries:
        raise ValueError(f"Le jeu « {split} » ne contient aucune image.")
    return hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()[:16]


def load_prepared() -> dict[str, Any] | None:
    manifest = read_json(PREPARED_MANIFEST)
    if manifest is None or not all((PREPARED_DIR / split).is_dir() for split in ("train", "val", "test")):
        return None
    if not manifest.get("test_fingerprint") or not manifest.get("val_fingerprint"):
        # Préparation antérieure aux empreintes : calcul une seule fois, puis enregistrement.
        manifest.update(test_fingerprint=split_fingerprint("test"), val_fingerprint=split_fingerprint("val"))
        save_prepared(manifest)
    return manifest


def same_split(record: dict[str, Any] | None, manifest: dict[str, Any] | None, split: str) -> bool:
    """Le modèle / l'évaluation `record` porte-t-il sur le même jeu `split` (« test » ou « val ») que la
    préparation actuelle ? Empreinte si elle existe des deux côtés, sinon même préparation (`dataset_id`)."""
    if not record or not manifest:
        return False
    key = f"{split}_fingerprint"
    if record.get(key) and manifest.get(key):
        return record[key] == manifest[key]
    return record.get("dataset_id") == manifest.get("dataset_id")
