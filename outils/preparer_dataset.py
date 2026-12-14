"""Télécharge (si besoin) le dataset Kaggle, l'enregistre comme dataset actif et crée la préparation de référence.

    .venv\\Scripts\\python.exe outils\\preparer_dataset.py

Appelé par telecharger_dataset.bat. Même réglage que les modèles fournis : test officiel complet, validation
tirée avec la seed 42, 400 images d'entraînement par classe (tirage seed 42). Vérifie ensuite les empreintes
du test et de la validation : si elles diffèrent des empreintes attendues, les modèles fournis ne sont pas
comparables (page Évaluation) et un avertissement clair est affiché.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # les chemins du dataset sont enregistrés relativement à la racine du projet

KAGGLE_DATASET = "ravirajsinh45/real-life-industrial-dataset-of-casting-product"
MAX_PER_CLASS, SAMPLE_SEED = 400, 42
EXPECTED = {"test_fingerprint": "84af3e8397e72197", "val_fingerprint": "784d58567ddf66b6"}


def main() -> int:
    os.environ.setdefault("KAGGLEHUB_CACHE", str(Path("data") / "kaggle"))
    import kagglehub

    from src.repositories.workspace import load_prepared, save_source
    from src.services.datasets import find_dataset_root, inspect_dataset
    from src.services.preprocessing import prepare_dataset

    print("1/3 Téléchargement du dataset Kaggle (environ 100 Mo, sans compte Kaggle ; rien si déjà présent) ...")
    downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    root = find_dataset_root(downloaded)
    if root is None:
        print(f"ERREUR : dataset introuvable dans {downloaded}")
        return 1
    try:
        root = root.resolve().relative_to(ROOT)
    except ValueError:
        pass
    summary = inspect_dataset(root)
    save_source(summary)
    print(f"    Dataset actif : {summary['total']} images ({root})")

    print(f"2/3 Préparation : test officiel, validation seed 42, {MAX_PER_CLASS} images d'entraînement par classe ...")
    prepare_dataset(summary, None, MAX_PER_CLASS, sample_seed=SAMPLE_SEED)
    manifest = load_prepared()

    print("3/3 Vérification des empreintes ...")
    wrong = {key: manifest.get(key) for key, value in EXPECTED.items() if manifest.get(key) != value}
    for key, value in EXPECTED.items():
        print(f"    {key.split('_')[0]:4} : {manifest.get(key)} (attendue {value})")
    if wrong:
        print()
        print("*" * 78)
        print("ATTENTION : les empreintes ne correspondent pas à celles des modèles fournis.")
        print("La page Évaluation ne pourra pas comparer ces modèles sur ce jeu de test.")
        print("Cause probable : dataset Kaggle différent ou incomplet. Relancez telecharger_dataset.bat.")
        print("*" * 78)
        return 2
    print("    OK : mêmes jeux de test et de validation que les modèles fournis.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
