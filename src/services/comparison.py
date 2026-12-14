"""Synthèse du tableau de comparaison : moyenne ± écart-type par architecture (plusieurs seeds).

Un seul entraînement ne suffit pas pour classer deux modèles : en changeant seulement la seed (tirage des
images, initialisation, augmentation), le nombre de défauts acceptés varie déjà d'une ou deux pièces.
On regroupe donc les modèles entraînés avec les MÊMES réglages (architecture, nombre d'images, fine-tuning,
appareil) et on donne la moyenne et l'écart-type de chaque indicateur.
"""
import numpy as np
import pandas as pd

GROUP_KEYS = ["Architecture", "Images entraînement", "Fine-tuning", "Appareil"]
SUMMARY_METRICS = ["Défauts acceptés", "Bonnes pièces rejetées", "Défauts acceptés (tri 3 issues)",
                   "% contrôle humain", "AUC", "Accuracy (seuil 0,5)", "Accuracy (seuil réglé)", "Seuil",
                   "Durée entraînement (min)"]


def _device(text: str) -> str:
    return "GPU" if str(text).startswith("GPU") else "CPU"


def summary_by_architecture(table: pd.DataFrame, min_runs: int = 1) -> pd.DataFrame:
    """Une ligne par groupe de réglages : « Seeds » = nombre d'entraînements, puis « moyenne ± écart-type »."""
    table = table[table["Architecture"] != "Vote"] if not table.empty else table
    if table.empty:
        return pd.DataFrame()
    frame = table.assign(Appareil=table["Appareil entraînement"].map(_device))
    rows = []
    for keys, group in frame.groupby(GROUP_KEYS, sort=False):
        if len(group) < min_runs:
            continue
        row = dict(zip(GROUP_KEYS, keys))
        row["Entraînements"] = len(group)
        row["Seeds"] = ", ".join(str(s) for s in group["Seed"])
        for metric in SUMMARY_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            digits = 4 if metric in ("AUC", "Accuracy (seuil 0,5)", "Accuracy (seuil réglé)", "Seuil") else 1
            spread = values.std(ddof=1) if values.size > 1 else float("nan")
            row[metric] = (f"{values.mean():.{digits}f} ± {spread:.{digits}f}" if values.size > 1
                           else f"{values.mean():.{digits}f}")
        rows.append(row)
    return pd.DataFrame(rows)


DOUBTFUL_LABELS = {"def_front/cast_def_0_150.png"}  # ratée par tous les modèles, rien de visible : étiquette douteuse


def vote_models(model_paths: list) -> list:
    """Les 4 modèles du vote : pour chaque architecture, le plus récent entraîné avec la seed 42 sur 400 images
    par classe (YOLO : version GPU de préférence). PatchCore n'est pas inclus (méthode différente)."""
    from src.repositories.artifacts import load_metadata

    chosen = {}
    for path in model_paths:  # du plus récent au plus ancien
        meta = load_metadata(path) or {}
        arch = meta.get("architecture")
        if arch in ("VGG16", "ResNet50", "MobileNetV2", "YOLO11n-cls") and arch not in chosen \
                and meta.get("train_seed", meta.get("seed")) == 42 and meta.get("max_per_class") == 400 \
                and (arch != "YOLO11n-cls" or str(meta.get("training_device", "")).startswith("GPU")):
            chosen[arch] = path
    return [chosen[a] for a in ("VGG16", "ResNet50", "MobileNetV2", "YOLO11n-cls") if a in chosen]


def row_without(path, exclude: set[str] = DOUBTFUL_LABELS) -> dict:
    """Indicateurs principaux d'un modèle recalculés SANS certaines pièces du test (scores enregistrés)."""
    from src.repositories.artifacts import load_evaluation, load_metadata
    from src.schemas import ACCEPTED, HUMAN_CHECK
    from src.services.decision import decide_many, doubt_factor

    meta, result = load_metadata(path), load_evaluation(path)
    rows = [r for r in result["scores"] if r["fichier"] not in exclude]
    p = np.array([r["p_defaut"] for r in rows])
    truth = np.array([r["defaut"] for r in rows])
    rejected = p >= meta["threshold"]
    decisions = decide_many(p, meta["threshold"], doubt_factor(meta))
    return {"Défauts acceptés": int((~rejected & truth).sum()), "Bonnes pièces rejetées": int((rejected & ~truth).sum()),
            "Défauts acceptés (tri 3 issues)": int(((decisions == ACCEPTED) & truth).sum()),
            "% contrôle humain": round(100 * float((decisions == HUMAN_CHECK).mean()), 1), "Pièces de test": len(rows)}


def val_scores_path(model_path):
    return model_path.with_suffix(".val.json")


def save_val_scores(model_path) -> dict:
    """Calcule et enregistre P(défaut) de chaque image de VALIDATION (sans réentraîner) -> <modèle>.val.json."""
    from src.repositories.artifacts import load_model_bundle
    from src.repositories.workspace import load_prepared, same_split, write_json
    from src.services.prediction import p_defect_for_sources
    from src.services.preprocessing import list_prepared

    bundle, manifest = load_model_bundle(model_path), load_prepared()
    if not same_split(bundle.metadata, manifest, "val"):
        raise ValueError(f"{model_path.name} : validation différente de la validation actuelle.")
    paths, labels, classes = list_prepared("val")
    p = p_defect_for_sources(bundle, paths, apply_crop=False)
    content = {"val_fingerprint": manifest["val_fingerprint"],
               "scores": [{"fichier": f"{classes[l]}/{q.name}", "defaut": bool(l == bundle.metadata["defect_index"]),
                           "p_defaut": float(s)} for q, l, s in zip(paths, labels, p)]}
    write_json(val_scores_path(model_path), content)
    return content


def choose_vote_rule(model_paths: list, target_recall: float = 0.995) -> dict:
    """Règle de vote choisie sur la VALIDATION, avec le même critère que les seuils : parmi les règles
    « rejet si au moins k modèles rejettent » dont le rappel des défauts en validation atteint `target_recall`,
    on garde celle qui rejette le moins de bonnes pièces (k le plus grand)."""
    from src.repositories.artifacts import load_metadata
    from src.repositories.workspace import read_json

    votes, truth = None, None
    for path in model_paths:
        content, meta = read_json(val_scores_path(path)), load_metadata(path)
        if content is None:
            raise ValueError(f"Scores de validation absents pour {path.name} (save_val_scores).")
        rows = sorted(content["scores"], key=lambda r: r["fichier"])
        p = np.array([r["p_defaut"] for r in rows])
        truth = np.array([r["defaut"] for r in rows])
        votes = (p >= meta["threshold"]).astype(int) + (0 if votes is None else votes)
    table = []
    for k in range(1, len(model_paths) + 1):
        rejected = votes >= k
        table.append({"k": k, "rappel validation": float(rejected[truth].mean()),
                      "défauts acceptés (val)": int((~rejected & truth).sum()),
                      "bonnes rejetées (val)": int((rejected & ~truth).sum()),
                      "défauts val": int(truth.sum()), "bonnes val": int((~truth).sum())})
    eligible = [row for row in table if row["rappel validation"] >= target_recall]
    chosen = max(eligible, key=lambda r: r["k"]) if eligible else table[0]
    return {"k": chosen["k"], "table": table, "target_recall": target_recall}


def vote_row(model_paths: list, min_votes: int = 2, exclude: set[str] | None = None) -> dict:
    """Ligne « Vote k/n » du tableau, calculée à partir des évaluations ENREGISTRÉES (aucun réentraînement).

    Chaque modèle garde son propre seuil réglé sur la validation et son facteur de doute.
    - tri binaire : REJET si au moins `min_votes` modèles ont P(défaut) >= leur seuil ;
    - tri à 3 issues : REJET si au moins `min_votes` modèles disent REJET ; sinon CONTRÔLE HUMAIN si
      (REJET + CONTRÔLE HUMAIN) atteint `min_votes` ; sinon ACCEPTÉ.
    `exclude` : fichiers de test à retirer (ex. pièce probablement mal étiquetée).
    """
    from src.repositories.artifacts import load_evaluation, load_metadata
    from src.schemas import HUMAN_CHECK, REJECTED
    from src.services.decision import decide_many, doubt_factor

    exclude = exclude or set()
    votes, votes3, humans3, truth = None, None, None, None
    names = []
    for path in model_paths:
        meta, result = load_metadata(path), load_evaluation(path)
        rows = [r for r in result["scores"] if r["fichier"] not in exclude]
        rows.sort(key=lambda r: r["fichier"])
        p = np.array([r["p_defaut"] for r in rows])
        is_defect = np.array([r["defaut"] for r in rows])
        decisions = decide_many(p, meta["threshold"], doubt_factor(meta))
        binary = (p >= meta["threshold"]).astype(int)
        if votes is None:
            votes, votes3, humans3, truth = np.zeros_like(binary), np.zeros_like(binary), np.zeros_like(binary), is_defect
        votes += binary
        votes3 += decisions == REJECTED
        humans3 += decisions == HUMAN_CHECK
        names.append(meta["architecture"])
    rejected = votes >= min_votes
    reject3 = votes3 >= min_votes
    human3 = ~reject3 & (votes3 + humans3 >= min_votes)
    accepted3 = ~reject3 & ~human3
    n = len(truth)
    return {
        "Modèle": f"Vote {min_votes}/{len(model_paths)} ({' + '.join(names)})", "Architecture": "Vote",
        "Images entraînement": "", "Seed": "", "Seed tirage": "", "Fine-tuning": "non",
        "Accuracy (seuil réglé)": round(float((rejected == truth).mean()), 4),
        "Défauts acceptés": int((~rejected & truth).sum()), "Bonnes pièces rejetées": int((rejected & ~truth).sum()),
        "Défauts acceptés (tri 3 issues)": int((accepted3 & truth).sum()),
        "% contrôle humain": round(100 * float(human3.mean()), 1), "Pièces de test": n,
    }


def compare_groups(a: np.ndarray, b: np.ndarray) -> dict:
    """Écart entre deux architectures sur un indicateur : test de Welch (petits effectifs : prudence)."""
    from scipy import stats

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    result = {"moyenne A": a.mean(), "moyenne B": b.mean(), "écart": a.mean() - b.mean()}
    if len(a) > 1 and len(b) > 1 and (a.std() > 0 or b.std() > 0):
        result["p-valeur (Welch)"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    return result
