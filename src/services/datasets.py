import io
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from PIL import Image

from src.config import (DATA_DIR, IGNORED_DIRECTORIES, IMAGE_EXTENSIONS, MAX_ZIP_ENTRY_BYTES,
                        MAX_ZIP_TOTAL_BYTES)

TRAIN_NAMES = ("train", "training")
TEST_NAMES = ("test", "testing")


def _is_ignored_name(name: str) -> bool:
    """Fichiers système macOS, dossiers cachés et dossiers explicitement ignorés (casting_512x512)."""
    return name == "__MACOSX" or name.startswith(".") or name.lower() in IGNORED_DIRECTORIES


def extract_dataset_zip(zip_bytes: bytes, destination: Path | None = None) -> Path:
    """Extrait un ZIP de manière sûre puis retourne la racine du dataset."""
    target = destination or DATA_DIR / "source"
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True, exist_ok=True)
    root = target.resolve()
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
            entries = archive.infolist()
            for item in entries:
                resolved = (root / item.filename).resolve()
                if root not in resolved.parents and resolved != root:
                    raise ValueError("L’archive contient un chemin de fichier non autorisé.")
                if item.file_size > MAX_ZIP_ENTRY_BYTES:
                    raise ValueError("Un fichier de l’archive dépasse la limite de 100 Mo.")
            if sum(item.file_size for item in entries) > MAX_ZIP_TOTAL_BYTES:
                raise ValueError("Le contenu décompressé de l’archive dépasse la limite de 10 Go.")
            for item in entries:
                parts = PurePosixPath(item.filename.replace("\\", "/")).parts
                if not any(_is_ignored_name(part) for part in parts):
                    archive.extract(item, root)
    except (zipfile.BadZipFile, OSError) as exc:
        raise ValueError(f"Archive ZIP invalide : {exc}") from exc
    dataset_root = find_dataset_root(target)
    if dataset_root is None:
        raise ValueError("Aucun dossier de classes trouvé. Le ZIP doit contenir un dossier par classe "
                         "(éventuellement rangés dans train/ et test/).")
    return dataset_root


def class_directories(root: Path) -> list[Path]:
    directories = (p for p in root.iterdir() if p.is_dir() and not _is_ignored_name(p.name))
    return sorted(directories, key=lambda p: p.name.lower())


def _has_images(directory: Path) -> bool:
    return any(f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS for f in directory.iterdir())


def _is_class_directory(directory: Path) -> bool:
    classes = class_directories(directory)
    return len(classes) >= 2 and all(_has_images(c) for c in classes)


def _split_subdirectory(directory: Path, names: tuple[str, ...]) -> Path | None:
    for child in directory.iterdir():
        if child.is_dir() and child.name.lower() in names:
            return child
    return None


def find_split_directory(directory: Path) -> tuple[Path, Path] | None:
    """Retourne (train, test) si `directory` contient un découpage déjà fait avec les mêmes classes."""
    train, test = _split_subdirectory(directory, TRAIN_NAMES), _split_subdirectory(directory, TEST_NAMES)
    if train is None or test is None or not (_is_class_directory(train) and _is_class_directory(test)):
        return None
    if [c.name for c in class_directories(train)] != [c.name for c in class_directories(test)]:
        return None
    return train, test


def _candidate_directories(base: Path):
    yield base
    for directory in sorted(p for p in base.rglob("*") if p.is_dir()):
        if not any(_is_ignored_name(part) for part in directory.relative_to(base).parts):
            yield directory


def find_dataset_root(base: Path) -> Path | None:
    """Racine du dataset : dossier contenant train/ + test/ (prioritaire) ou un dossier par classe."""
    for directory in _candidate_directories(base):
        if find_split_directory(directory):
            return directory
    for directory in _candidate_directories(base):
        if directory.name.lower() not in TRAIN_NAMES + TEST_NAMES and _is_class_directory(directory):
            return directory
    return None


def _is_readable(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:  # Pillow lève des types variés selon le format corrompu
        return False


def scan_class(class_dir: Path) -> tuple[list[Path], list[Path]]:
    """Retourne (images lisibles, images illisibles), triées pour rester reproductible."""
    candidates = sorted(p for p in class_dir.rglob("*") if p.is_file()
                        and p.suffix.lower() in IMAGE_EXTENSIONS and not _is_ignored_name(p.name))
    valid: list[Path] = []
    invalid: list[Path] = []
    for path in candidates:
        (valid if _is_readable(path) else invalid).append(path)
    return valid, invalid


def _scan_classes(root: Path) -> tuple[dict[str, int], list[str], str | None]:
    counts: dict[str, int] = {}
    invalid: list[str] = []
    sample: str | None = None
    for class_dir in class_directories(root):
        valid_images, invalid_images = scan_class(class_dir)
        counts[class_dir.name] = len(valid_images)
        invalid.extend(str(p) for p in invalid_images)
        if sample is None and valid_images:
            sample = str(valid_images[0])
    if len(counts) < 2:
        raise ValueError("Il faut au moins deux dossiers de classes.")
    if any(count == 0 for count in counts.values()):
        raise ValueError("Chaque classe doit contenir au moins une image lisible.")
    return counts, invalid, sample


def inspect_dataset(root: Path) -> dict[str, object]:
    """Résumé du dataset. layout = "split" (train/test fournis) ou "classes" (à découper 70/15/15)."""
    if not root.is_dir():
        raise ValueError("Le dossier de données n’existe pas.")
    split = find_split_directory(root)
    if split is None:
        counts, invalid, sample = _scan_classes(root)
        return {"root": str(root), "layout": "classes", "classes": counts, "splits": None,
                "total": sum(counts.values()), "invalid": invalid, "sample": sample}
    train_dir, test_dir = split
    train_counts, invalid_train, sample = _scan_classes(train_dir)
    test_counts, invalid_test, _ = _scan_classes(test_dir)
    totals = {c: train_counts[c] + test_counts.get(c, 0) for c in train_counts}
    return {"root": str(root), "layout": "split", "train_dir": str(train_dir), "test_dir": str(test_dir),
            "classes": totals, "splits": {"train": train_counts, "test": test_counts},
            "total": sum(totals.values()), "invalid": invalid_train + invalid_test, "sample": sample}
