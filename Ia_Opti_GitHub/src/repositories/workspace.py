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


def load_prepared() -> dict[str, Any] | None:
    manifest = read_json(PREPARED_MANIFEST)
    if manifest is None or not all((PREPARED_DIR / split).is_dir() for split in ("train", "val", "test")):
        return None
    return manifest
