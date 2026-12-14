"""Règles de tri : seuil, zone de doute et décision à trois issues.

Zone de doute « en logit » : logit(p) = ln(p / (1 - p)) est le logarithme de la cote de défaut.
Une pièce part en CONTRÔLE HUMAIN si sa cote est entre cote(seuil) / facteur et cote(seuil) × facteur.
Avec facteur = 2 :
  - seuil 0,08 -> zone [0,04 ; 0,15]  (≈ [seuil/2 ; 2×seuil] pour les petits seuils)
  - seuil 0,50 -> zone [0,33 ; 0,67]
  - seuil 0,84 -> zone [0,72 ; 0,91]  (la zone reste étroite près de 1, contrairement à [seuil/2 ; 2×seuil])
"""
import math

import numpy as np

from src.config import DOUBT_FACTOR
from src.schemas import ACCEPTED, HUMAN_CHECK, REJECTED

_EPS = 1e-7


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def _sigmoid(x: float) -> float:
    return float(1 / (1 + math.exp(-x)))


def doubt_bounds(threshold: float, factor: float) -> tuple[float, float]:
    """Bornes de la zone de doute (en probabilité) autour du seuil."""
    center, margin = float(_logit(threshold)), math.log(max(factor, 1.0))
    return _sigmoid(center - margin), _sigmoid(center + margin)


def decide_many(p_defect, threshold: float, factor: float) -> np.ndarray:
    p = np.asarray(p_defect, dtype=float)
    margin = math.log(max(factor, 1.0))
    doubt = np.abs(_logit(p) - _logit(threshold)) < margin
    return np.where(doubt, HUMAN_CHECK, np.where(p >= threshold, REJECTED, ACCEPTED))


def decide(p_defect: float, threshold: float, factor: float) -> str:
    return str(decide_many([p_defect], threshold, factor)[0])


def doubt_factor(metadata: dict) -> float:
    """Facteur enregistré avec le modèle (valeur par défaut pour les modèles plus anciens)."""
    return float(metadata.get("doubt_factor", DOUBT_FACTOR))


def recall_threshold(p_defect, is_defect, target_recall: float) -> float:
    """Seuil le plus haut tel qu'au moins `target_recall` des pièces défectueuses aient P(défaut) >= seuil.

    Exemple : 200 défauts en validation et rappel visé 99,5 % -> on prend le 199e score le plus
    élevé parmi les défauts : 199 défauts sur 200 seront rejetés.
    """
    p = np.asarray(p_defect, dtype=float)
    defects = np.sort(p[np.asarray(is_defect, dtype=bool)])[::-1]
    if defects.size == 0:
        return 0.5
    k = max(1, math.ceil(target_recall * defects.size - 1e-9))
    # Bornes de sécurité : un seuil 0 ou 1 n'aurait pas de sens pour le tri.
    return float(np.clip(defects[k - 1], 0.001, 0.99))


def find_defect_class(classes: list[str]) -> str | None:
    """Devine la classe « défaut » d'après son nom (def_front, defect, defaut…)."""
    for name in classes:
        if name.lower().startswith("def") or "defect" in name.lower() or "defaut" in name.lower():
            return name
    return None


def true_label_from_filename(filename: str, classes: list[str], defect_class: str) -> str | None:
    """cast_def_0_12.jpeg -> classe défaut ; cast_ok_0_7.jpeg -> classe conforme ; sinon préfixe = nom de classe."""
    name = filename.lower()
    ok_classes = [c for c in classes if c != defect_class]
    if name.startswith(("cast_def_", "def_")) or "_def_" in name:
        return defect_class
    if (name.startswith(("cast_ok_", "ok_")) or "_ok_" in name) and len(ok_classes) == 1:
        return ok_classes[0]
    matches = [c for c in classes if name.startswith(c.lower())]
    return max(matches, key=len) if matches else None
