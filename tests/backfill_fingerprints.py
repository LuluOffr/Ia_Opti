"""Ajoute rétroactivement les empreintes de test et de validation aux modèles existants.

    .\\.venv\\Scripts\\python.exe -m tests.backfill_fingerprints

Une empreinte n'est ajoutée que si l'on est SÛR que le modèle a été évalué sur le test actuel :
1. le modèle vient de la préparation actuelle (même `dataset_id`), donc mêmes validation et test ;
2. et la liste des fichiers de son évaluation (.eval.json) est exactement celle du test actuel.
Seuls des champs sont ajoutés : poids, seuil et résultats ne changent pas.
"""
import sys

from src.repositories.artifacts import list_models, load_evaluation, load_metadata, save_evaluation, save_metadata
from src.repositories.workspace import load_prepared
from src.services.preprocessing import list_prepared


def main() -> int:
    manifest = load_prepared()  # calcule et enregistre les empreintes de la préparation si besoin
    if manifest is None:
        print("Aucune préparation : rien à faire.")
        return 1
    paths, labels, classes = list_prepared("test")
    current_test = sorted(f"{classes[l]}/{p.name}" for p, l in zip(paths, labels))
    print(f"Préparation {manifest['dataset_id']} : test {manifest['test_fingerprint']} "
          f"({len(current_test)} images), validation {manifest['val_fingerprint']}")
    for path in list_models():
        metadata, result = load_metadata(path) or {}, load_evaluation(path)
        if metadata.get("test_fingerprint"):
            print(f"  {path.name} : empreinte déjà présente ({metadata['test_fingerprint']})")
            continue
        if metadata.get("dataset_id") != manifest["dataset_id"]:
            print(f"  {path.name} : autre préparation, empreinte inconnue -> non modifié")
            continue
        evaluated = sorted(row["fichier"] for row in (result or {}).get("scores", []))
        if result is not None and evaluated != current_test:
            print(f"  {path.name} : liste de test de l'évaluation différente -> non modifié")
            continue
        metadata.update(test_fingerprint=manifest["test_fingerprint"], val_fingerprint=manifest["val_fingerprint"],
                        fingerprint_backfilled=True)
        save_metadata(path, metadata)
        if result is not None:
            result.update(test_fingerprint=manifest["test_fingerprint"])
            save_evaluation(path, result)
        print(f"  {path.name} : empreintes ajoutées (évaluation vérifiée sur {len(evaluated)} images)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
