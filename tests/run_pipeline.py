"""Parcours complet sans interface : données -> préparation -> entraînement -> évaluation -> prédiction.

Exemples (depuis la racine du projet) :
    .\\.venv\\Scripts\\python.exe -m tests.run_pipeline --dataset data\\kaggle\\... --max 100 --epochs 1
    .\\.venv\\Scripts\\python.exe -m tests.run_pipeline --skip-prepare --archs VGG16 YOLO11n-cls --epochs 10

Pour chaque modèle, vérifie que la même image donne la même P(défaut) en évaluation et en prédiction.
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np

from src.config import SEED
from src.repositories.artifacts import load_model_bundle, save_evaluation
from src.repositories.workspace import load_prepared, save_source
from src.schemas import TrainingConfig
from src.services.architectures import ALL_ARCHITECTURES
from src.services.datasets import find_dataset_root, inspect_dataset
from src.services.decision import find_defect_class
from src.services.evaluation import comparison_row, evaluate_model
from src.services.jobs import run_training
from src.services.prediction import inspect_batch, inspect_image
from src.services.preprocessing import list_prepared, prepare_dataset

TOLERANCE = 1e-5


def check_consistency(bundle, evaluation: dict, source_root: Path | None) -> float:
    """Compare P(défaut) de l'évaluation et de la page Prédiction pour quelques images du test."""
    paths, labels, classes = list_prepared("test")
    scores = {row["fichier"]: row["p_defaut"] for row in evaluation["scores"]}
    worst = 0.0
    picks = [0, len(paths) // 2, len(paths) - 1]
    for i in picks:
        path = paths[i]
        key = f"{classes[labels[i]]}/{path.name}"
        # 1) image préparée (PNG) envoyée comme un fichier uploadé dans Streamlit
        upload = io.BytesIO(path.read_bytes())
        upload.name = path.name
        p_upload = inspect_image(bundle, upload).p_defect
        worst = max(worst, abs(p_upload - scores[key]))
        # 2) image d'origine Kaggle (JPEG) si on la retrouve
        if source_root is not None:
            originals = list(source_root.rglob(f"test/{classes[labels[i]]}/{path.stem}.*"))
            if originals:
                worst = max(worst, abs(inspect_image(bundle, originals[0]).p_defect - scores[key]))
    # 3) tri d'un lot : même chemin que la page Tri d'un lot
    lot = inspect_batch(bundle, [paths[i] for i in picks], 0.5, 2.0)
    for i, p in zip(picks, lot["p_defect"]):
        worst = max(worst, abs(p - scores[f"{classes[labels[i]]}/{paths[i].name}"]))
    return worst


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--max", type=int, default=None, help="images max par classe (train)")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--archs", nargs="*", default=ALL_ARCHITECTURES,
                        help="architectures à entraîner (aucune : préparation seule)")
    parser.add_argument("--fine-tune", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="seed d'entraînement (initialisation, augmentation, ordre des lots)")
    parser.add_argument("--sample-seed", type=int, default=SEED,
                        help="seed du tirage des --max images par classe (validation et test inchangés)")
    args = parser.parse_args()

    source_root = None
    if not args.skip_prepare:
        root = find_dataset_root(args.dataset)
        summary = inspect_dataset(root)
        save_source(summary)
        print(f"Dataset : {summary['layout']} {summary['splits'] or summary['classes']}")
        t = time.perf_counter()
        manifest = prepare_dataset(summary, None, args.max, sample_seed=args.sample_seed)
        print(f"Préparation ({time.perf_counter() - t:.0f} s) : {manifest['recap']} · seed tirage "
              f"{manifest.get('sample_seed')} · test {manifest['test_fingerprint']} · val {manifest['val_fingerprint']}")
        source_root = Path(summary["root"])
    manifest = load_prepared()
    source_root = source_root or Path(manifest["source"])
    defect_class = find_defect_class(list(manifest["recap"]))

    failures = 0
    for arch in args.archs:
        print(f"\n===== {arch} =====", flush=True)
        config = TrainingConfig(arch, args.epochs, defect_class, fine_tune=args.fine_tune, seed=args.seed)
        t = time.perf_counter()
        path = run_training(config, lambda e, n, logs: print(f"  époque {e}/{n} {logs}", flush=True),
                            lambda message: print(f"  {message}", flush=True))
        print(f"  modèle : {path.name} ({time.perf_counter() - t:.0f} s au total)")
        bundle = load_model_bundle(path)
        evaluation = evaluate_model(bundle)
        save_evaluation(path, evaluation)
        gap = check_consistency(bundle, evaluation, source_root)
        status = "OK" if gap <= TOLERANCE else "ÉCHEC"
        failures += gap > TOLERANCE
        print(f"  cohérence évaluation/prédiction : écart max {gap:.2e} -> {status}")
        if bundle.metadata.get("format") == "keras":
            from src.services.gradcam import gradcam

            image, heatmap, p = gradcam(bundle, list_prepared("test")[0][0])
            assert heatmap.shape == image.shape[:2] and np.isfinite(heatmap).all()
            print(f"  Grad-CAM OK (P(défaut) = {p:.3f})")
        print(f"  {comparison_row(path)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
