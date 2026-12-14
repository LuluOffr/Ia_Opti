"""Préparation des jeux train / val / test dans data/prepared/{train,val,test}/<classe>.

Ce format est lu tel quel par Keras (nos services) et par Ultralytics YOLO-cls.
"""
import random
import shutil
import uuid
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import PREPARED_DIR, SEED, VALIDATION_RATIO
from src.repositories.workspace import clear_prepared, save_prepared, split_fingerprint
from src.schemas import CropConfig
from src.services.datasets import class_directories, scan_class
from src.services.imaging import crop_image


def preview_image(path: Path, crop: CropConfig) -> tuple[Image.Image, Image.Image]:
    with Image.open(path) as image:
        original = image.convert("RGB")
    return original, crop_image(original, crop)


def _split_without_test(files: list[Path], train_ratio: float, validation_ratio: float) -> dict[str, list[Path]]:
    train_n = max(1, int(len(files) * train_ratio))
    val_n = max(1, int(len(files) * validation_ratio))
    if train_n + val_n >= len(files):
        train_n, val_n = len(files) - 2, 1
    return {"train": files[:train_n], "val": files[train_n:train_n + val_n], "test": files[train_n + val_n:]}


def _split_with_official_test(train_files: list[Path], test_files: list[Path],
                              validation_ratio: float) -> dict[str, list[Path]]:
    val_n = max(1, round(len(train_files) * validation_ratio))
    return {"train": train_files[val_n:], "val": train_files[:val_n], "test": test_files}


def _write_images(paths: list[Path], out_dir: Path, crop: CropConfig | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    for path in paths:
        # On garde le nom d'origine (cast_def_0_12.png) : vraie classe lisible dans les exports.
        stem, suffix = path.stem, 1
        while stem.lower() in used:
            stem, suffix = f"{path.stem}_{suffix}", suffix + 1
        used.add(stem.lower())
        try:
            with Image.open(path) as image:
                # PNG : aucune perte supplémentaire par rapport à l'image d'origine décodée.
                crop_image(image.convert("RGB"), crop).save(out_dir / f"{stem}.png", format="PNG")
        except OSError as exc:
            raise ValueError(f"Impossible de traiter {path}: {exc}") from exc


def list_prepared(split: str) -> tuple[list[Path], list[int], list[str]]:
    """Fichiers d'un split préparé : (chemins, index de classe, classes triées par ordre alphabétique).

    L'ordre alphabétique des classes est aussi celui de Keras et d'Ultralytics.
    """
    split_dir = PREPARED_DIR / split
    if not split_dir.is_dir():
        raise ValueError(f"Le jeu « {split} » n’existe pas. Relancez la préparation.")
    classes = [d.name for d in class_directories(split_dir)]
    paths: list[Path] = []
    labels: list[int] = []
    for index, name in enumerate(classes):
        files = sorted(p for p in (split_dir / name).iterdir() if p.suffix.lower() == ".png")
        paths.extend(files)
        labels.extend([index] * len(files))
    return paths, labels, classes


def prepare_dataset(summary: dict[str, Any], crop: CropConfig | None = None, max_per_class: int | None = None,
                    train_ratio: float = 0.70, validation_ratio: float = VALIDATION_RATIO,
                    sample_seed: int = SEED) -> dict[str, Any]:
    """Crée le découpage.

    - Dataset avec train/test fournis (Kaggle) : test officiel COMPLET, validation = 15 % du train.
    - Dataset sans découpage : 70 / 15 / 15 par classe.
    - Validation et test sont TOUJOURS tirés avec la seed 42 (SEED) : ils ne changent jamais.
    - `max_per_class` limite seulement le jeu d'entraînement : tirage des N images avec `sample_seed`.
      Avec sample_seed = 42, on retrouve exactement le tirage historique (premières images du mélange seed 42).
    """
    if max_per_class is not None and max_per_class < 1:
        raise ValueError("Le nombre d’images par classe doit être positif.")
    layout = summary.get("layout", "classes")
    randomizer = random.Random(SEED)

    # Toutes les vérifications sont faites avant de toucher à la préparation existante.
    groups_by_class: dict[str, dict[str, list[Path]]] = {}
    if layout == "split":
        if not 0 < validation_ratio < 1:
            raise ValueError("La part de validation doit être comprise entre 0 et 1.")
        train_dir, test_dir = Path(summary["train_dir"]), Path(summary["test_dir"])
        for class_dir in class_directories(train_dir):
            train_files = scan_class(class_dir)[0]
            test_files = scan_class(test_dir / class_dir.name)[0]
            if len(train_files) < 2:
                raise ValueError(f"La classe {class_dir.name} doit contenir au moins 2 images d’entraînement.")
            randomizer.shuffle(train_files)
            groups_by_class[class_dir.name] = _split_with_official_test(train_files, test_files, validation_ratio)
    else:
        if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
            raise ValueError("Les proportions de train et validation doivent être positives "
                             "et leur somme inférieure à 1.")
        for class_dir in class_directories(Path(summary["root"])):
            files = scan_class(class_dir)[0]
            if len(files) < 3:
                raise ValueError(f"La classe {class_dir.name} doit contenir au moins 3 images pour le split.")
            randomizer.shuffle(files)
            groups_by_class[class_dir.name] = _split_without_test(files, train_ratio, validation_ratio)

    available_train = {c: len(g["train"]) for c, g in groups_by_class.items()}
    if max_per_class:
        sampler = random.Random(sample_seed)
        for groups in groups_by_class.values():
            train = groups["train"]  # déjà mélangé avec la seed 42
            if sample_seed != SEED:  # autre tirage parmi les MÊMES images restantes (validation intacte)
                train = sampler.sample(sorted(train), len(train))
            groups["train"] = train[:max_per_class]

    clear_prepared()
    if PREPARED_DIR.exists():
        shutil.rmtree(PREPARED_DIR)
    recap: dict[str, dict[str, int]] = {}
    for class_name, groups in groups_by_class.items():
        recap[class_name] = {}
        for split, paths in groups.items():
            _write_images(paths, PREPARED_DIR / split / class_name, crop)
            recap[class_name][split] = len(paths)

    crop_dict = crop.to_dict() if crop is not None and not crop.is_identity else None
    manifest = {"dataset_id": uuid.uuid4().hex, "source": summary["root"], "layout": layout,
                "crop": crop_dict, "seed": SEED, "max_per_class": max_per_class,
                "sample_seed": sample_seed if max_per_class else None,
                "train_available": available_train,
                "train_ratio": None if layout == "split" else train_ratio,
                "validation_ratio": validation_ratio, "recap": recap,
                "test_fingerprint": split_fingerprint("test"), "val_fingerprint": split_fingerprint("val")}
    save_prepared(manifest)
    return manifest
