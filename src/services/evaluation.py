"""Évaluation sur le jeu de test et tableau de comparaison des modèles."""
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, roc_auc_score

from src.repositories.artifacts import (ModelBundle, load_evaluation, load_metadata, model_size_mb,
                                       save_metadata)
from src.repositories.workspace import load_prepared, same_split
from src.schemas import ACCEPTED, DECISIONS, HUMAN_CHECK, REJECTED
from src.services.decision import decide_many, doubt_bounds, doubt_factor, recall_threshold
from src.services.prediction import inference_device, p_defect_for_sources
from src.services.preprocessing import list_prepared

OK_LABEL, DEFECT_LABEL = "OK", "DÉFAUT"


def binary_metrics(is_defect: np.ndarray, p_defect: np.ndarray, threshold: float) -> dict:
    """Résultats d'un tri binaire « rejeter si P(défaut) >= seuil »."""
    predicted = p_defect >= threshold
    tp = int(np.sum(predicted & is_defect))
    fn = int(np.sum(~predicted & is_defect))
    fp = int(np.sum(predicted & ~is_defect))
    tn = int(np.sum(~predicted & ~is_defect))
    report = classification_report(is_defect.astype(int), predicted.astype(int), labels=[0, 1],
                                   target_names=[OK_LABEL, DEFECT_LABEL], output_dict=True, zero_division=0)
    return {"threshold": float(threshold), "accuracy": (tp + tn) / len(is_defect),
            "confusion_matrix": [[tn, fp], [fn, tp]],  # lignes = réalité, colonnes = prédiction (OK, DÉFAUT)
            "defects_accepted": fn, "good_rejected": fp, "defects_total": tp + fn, "good_total": tn + fp,
            "recall_defect": tp / (tp + fn) if tp + fn else float("nan"),
            "precision_defect": tp / (tp + fp) if tp + fp else float("nan"),
            "report": report}


def three_way(is_defect: np.ndarray, p_defect: np.ndarray, threshold: float, factor: float) -> dict:
    decisions = decide_many(p_defect, threshold, factor)
    low, high = doubt_bounds(threshold, factor)
    table = {truth: {d: int(np.sum((decisions == d) & mask)) for d in DECISIONS}
             for truth, mask in ((OK_LABEL, ~is_defect), (DEFECT_LABEL, is_defect))}
    counts = {d: int(np.sum(decisions == d)) for d in DECISIONS}
    return {"threshold": float(threshold), "factor": float(factor), "doubt_zone": [low, high],
            "counts": counts, "by_truth": table,
            "human_share": counts[HUMAN_CHECK] / len(decisions),
            # Le plus grave : une pièce défectueuse ACCEPTÉE sans contrôle humain.
            "defects_accepted": table[DEFECT_LABEL][ACCEPTED], "good_rejected": table[OK_LABEL][REJECTED]}


def evaluate_model(bundle: ModelBundle) -> dict:
    metadata = bundle.metadata
    manifest = load_prepared()
    if manifest is None:
        raise ValueError("Aucun jeu de données préparé.")
    # Un autre découpage pourrait mettre des images d'entraînement dans le test : on n'accepte qu'un test
    # IDENTIQUE (même empreinte), même si la préparation (dataset_id) est différente.
    if not same_split(metadata, manifest, "test"):
        raise ValueError("Ce modèle a été entraîné sur une préparation dont le jeu de test est différent "
                         "du test actuel : il n’est pas comparable. Réentraînez-le sur la préparation actuelle.")
    paths, labels, classes = list_prepared("test")
    if not paths:
        raise ValueError("Le jeu de test ne contient aucune image.")
    if classes != metadata["classes"]:
        raise ValueError("Les classes du jeu de test ne correspondent pas à celles du modèle.")
    is_defect = np.asarray(labels) == metadata["defect_index"]

    start = time.perf_counter()
    p_defect = p_defect_for_sources(bundle, paths, apply_crop=False)  # test déjà recadré à la préparation
    seconds = time.perf_counter() - start

    threshold, factor = metadata["threshold"], doubt_factor(metadata)
    auc = float(roc_auc_score(is_defect, p_defect)) if 0 < is_defect.sum() < len(is_defect) else float("nan")
    return {
        "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_id": metadata["dataset_id"], "evaluated_on_dataset_id": manifest["dataset_id"],
        "test_fingerprint": manifest["test_fingerprint"], "n_images": len(paths),
        "auc": auc, "seconds": seconds, "throughput": len(paths) / seconds, "device": inference_device(bundle),
        "tuned": binary_metrics(is_defect, p_defect, threshold),
        "default": binary_metrics(is_defect, p_defect, 0.5),
        "three_way": three_way(is_defect, p_defect, threshold, factor),
        # Scores conservés : permettent de rejouer le tri avec d'autres réglages sans recalcul.
        "scores": [{"fichier": f"{classes[l]}/{p.name}", "defaut": bool(d), "p_defaut": float(s)}
                   for p, l, d, s in zip(paths, labels, is_defect, p_defect)],
    }


def retune_threshold(bundle: ModelBundle, target_recall: float, factor: float) -> dict:
    """Recalcule le seuil sur la VALIDATION (sans réentraîner) et enregistre les nouveaux réglages.

    Le test n'intervient pas : il reste une mesure honnête. Relancer ensuite l'évaluation.
    """
    metadata = bundle.metadata
    manifest = load_prepared()
    if not same_split(metadata, manifest, "val"):
        raise ValueError("La validation de ce modèle n’existe plus (préparation avec une autre validation).")
    paths, labels, _ = list_prepared("val")
    is_defect = np.asarray(labels) == metadata["defect_index"]
    p_val = p_defect_for_sources(bundle, paths, apply_crop=False)
    threshold = recall_threshold(p_val, is_defect, target_recall)
    metadata.update(threshold=threshold, target_recall=target_recall, doubt_factor=factor,
                    val_recall_at_threshold=float((p_val[is_defect] >= threshold).mean()))
    metadata.pop("doubt_margin", None)  # ancienne marge absolue, remplacée par le facteur en logit
    save_metadata(bundle.path, metadata)
    return metadata


def training_seed(metadata: dict) -> int | None:
    """Seed d'entraînement (initialisation, augmentation, ordre des lots)."""
    return metadata.get("train_seed", metadata.get("seed"))


def sample_seed(metadata: dict) -> int | None:
    """Seed du tirage des « N images par classe » (None si tout le train a été utilisé)."""
    if not metadata.get("max_per_class"):
        return None
    return metadata.get("sample_seed", metadata.get("split_seed", metadata.get("seed")))


def comparison_row(model_path: Path) -> dict | None:
    """Une ligne du tableau de comparaison (None si le modèle n'a pas été évalué sur le test actuel)."""
    metadata, result, manifest = load_metadata(model_path), load_evaluation(model_path), load_prepared()
    if not metadata or not result or not same_split(result, manifest, "test"):
        return None
    tuned, three = result["tuned"], result["three_way"]
    per_class = metadata.get("max_per_class")
    return {
        "Modèle": model_path.name, "Architecture": metadata["architecture"],
        "Images entraînement": metadata.get("train_images"),
        "Images/classe (max)": per_class if per_class else "toutes",
        "Seed": training_seed(metadata),
        "Seed tirage": sample_seed(metadata) if per_class else "—",
        "Fine-tuning": "oui" if metadata.get("fine_tune") else "non",
        "Époques": metadata.get("epochs_run"),
        "Durée entraînement (min)": round(metadata.get("training_seconds", float("nan")) / 60, 1),
        "Appareil entraînement": metadata.get("training_device", "CPU"),
        "Seuil": round(metadata["threshold"], 3),
        "Accuracy (seuil 0,5)": round(result["default"]["accuracy"], 4),
        "Accuracy (seuil réglé)": round(tuned["accuracy"], 4),
        "AUC": round(result["auc"], 4),
        "Défauts acceptés": tuned["defects_accepted"],
        "Bonnes pièces rejetées": tuned["good_rejected"],
        "Défauts acceptés (tri 3 issues)": three["defects_accepted"],
        "% contrôle humain": round(100 * three["human_share"], 1),
        "Débit (pièces/s)": round(result["throughput"], 1),
        "Appareil prédiction": result.get("device", "CPU"),
        "Taille (Mo)": round(model_size_mb(model_path), 1),
    }
