"""Défauts ratés (faux négatifs) de chaque modèle sur le test -> rapport/defauts_rates/.

    .\\.venv\\Scripts\\python.exe -m tests.report_missed_defects

Une pièce défectueuse est « ratée » :
- au seuil réglé si P(défaut) < seuil (elle serait ACCEPTÉE dans un tri binaire) ;
- au tri à 3 issues si elle est ACCEPTÉE sans passer par le contrôle humain.
Pour chaque image ratée par au moins un modèle, on donne P(défaut) et la décision de TOUS les modèles,
et l'on enregistre l'image avec le Grad-CAM des modèles Keras.
Les scores viennent des évaluations enregistrées (.eval.json) : aucun modèle n'est réentraîné.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import PREPARED_DIR, ROOT_DIR  # noqa: E402
from src.repositories.artifacts import list_models, load_evaluation, load_metadata, load_model_bundle  # noqa: E402
from src.repositories.workspace import load_prepared, same_split  # noqa: E402
from src.schemas import ACCEPTED  # noqa: E402
from src.services.decision import decide, doubt_factor  # noqa: E402

OUT_DIR = ROOT_DIR / "rapport" / "defauts_rates"


def short_name(path: Path, metadata: dict) -> str:
    """« ResNet50 (24/11 10:53) » : lisible dans les tableaux et les figures."""
    stamp = path.stem.rsplit("_", 2)
    when = f"{stamp[-2][6:8]}/{stamp[-2][4:6]} {stamp[-1][:2]}h{stamp[-1][2:4]}" if len(stamp) == 3 else path.stem
    device = metadata.get("training_device", "CPU").split(" ")[0]
    suffix = f", {device}" if metadata.get("format") == "yolo" else ""
    return f"{metadata['architecture']} ({when}{suffix})"


def collect(models: list[Path], all_models: bool = False) -> tuple[pd.DataFrame, dict]:
    manifest = load_prepared()
    infos, scores = {}, {}
    for path in models:
        metadata, result = load_metadata(path), load_evaluation(path)
        if not metadata or not same_split(result, manifest, "test"):
            continue
        # Par défaut : les modèles de référence (seed 42, tirage 42). --all : tous (seeds de la tâche 3, etc.).
        if not all_models and (metadata.get("train_seed", metadata.get("seed")) != 42
                               or metadata.get("sample_seed", 42) != 42 or metadata.get("format") == "patchcore"):
            continue
        infos[path] = {"name": short_name(path, metadata), "threshold": metadata["threshold"],
                       "factor": doubt_factor(metadata), "metadata": metadata}
        scores[path] = {r["fichier"]: r["p_defaut"] for r in result["scores"] if r["defaut"]}
    rows = []
    defects = sorted(set().union(*[set(s) for s in scores.values()]))
    for fichier in defects:
        row = {"fichier": fichier}
        missed_by = []
        for path, info in infos.items():
            p = scores[path][fichier]
            binary_miss = p < info["threshold"]
            decision = decide(p, info["threshold"], info["factor"])
            row[f"P {info['name']}"] = p
            row[f"Décision {info['name']}"] = decision
            if binary_miss or decision == ACCEPTED:
                missed_by.append((info["name"], binary_miss, decision == ACCEPTED))
        if missed_by:
            row["ratée (seuil réglé) par"] = ", ".join(n for n, b, _ in missed_by if b) or "—"
            row["acceptée (tri 3 issues) par"] = ", ".join(n for n, _, a in missed_by if a) or "—"
            row["nb modèles (seuil réglé)"] = sum(b for _, b, _ in missed_by)
            rows.append(row)
    table = pd.DataFrame(rows).sort_values("nb modèles (seuil réglé)", ascending=False)
    return table, infos


def figure_for(fichier: str, infos: dict, keras_bundles: dict, row: pd.Series) -> Figure:
    from src.services.gradcam import gradcam, overlay

    source = PREPARED_DIR / "test" / fichier
    panels = [("Image d'origine (300×300)", np.asarray(Image.open(source).convert("RGB")))]
    for path, bundle in keras_bundles.items():
        image, heatmap, p = gradcam(bundle, source)
        name = infos[path]["name"]
        panels.append((f"Grad-CAM {name}\nP(défaut) = {p:.3f} · {row[f'Décision {name}']}", overlay(image, heatmap)))
    figure = Figure(figsize=(4 * len(panels), 4.8))
    for i, (title, image) in enumerate(panels, 1):
        axis = figure.add_subplot(1, len(panels), i)
        axis.imshow(image)
        axis.set_title(title, fontsize=9)
        axis.axis("off")
    probas = " · ".join(f"{info['name'].split(' (')[0]}{' GPU' if 'GPU' in info['name'] else ''} "
                        f"{row[f'P {info['name']}']:.3f}" for info in infos.values())
    figure.suptitle(f"Pièce défectueuse ratée : {fichier}\nP(défaut) de chaque modèle : {probas}", fontsize=10)
    figure.text(0.5, 0.035, "Grad-CAM : en rouge, les zones qui font monter P(défaut) ; en bleu, les zones neutres.",
                ha="center", fontsize=8)
    figure.text(0.5, 0.008, "Attention : quand P(défaut) est presque nulle, la carte est peu fiable (le modèle ne voit "
                            "presque rien à signaler) et peut pointer le fond ou un bord sans défaut.",
                ha="center", fontsize=8, color="darkred")
    figure.tight_layout(rect=(0, 0.06, 1, 0.9))
    return figure


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = list_models()
    table, infos = collect(models, "--all" in sys.argv)
    if table.empty:
        print("Aucun défaut raté.")
        return 0
    table.to_csv(OUT_DIR / "defauts_rates.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    keras_bundles = {p: load_model_bundle(p) for p in infos if infos[p]["metadata"].get("format") == "keras"}
    for _, row in table.iterrows():
        fichier = row["fichier"]
        stem = Path(fichier).stem
        Image.open(PREPARED_DIR / "test" / fichier).save(OUT_DIR / f"{stem}_original.png")
        figure_for(fichier, infos, keras_bundles, row).savefig(OUT_DIR / f"{stem}_gradcam.png", dpi=110)
        print(f"{fichier} : ratée par {row['ratée (seuil réglé) par']}")

    names = [info["name"] for info in infos.values()]
    lines = ["| Image | " + " | ".join(names) + " | Ratée (seuil réglé) par | Acceptée (tri 3 issues) par |",
             "|---" * (len(names) + 3) + "|"]
    for _, row in table.iterrows():
        cells = []
        for n in names:
            p, d = row[f"P {n}"], row[f"Décision {n}"]
            info = next(i for i in infos.values() if i["name"] == n)
            mark = "**" if p < info["threshold"] else ""
            cells.append(f"{mark}{p:.4f}{mark} ({d.lower()})")
        lines.append(f"| `{row['fichier']}` | " + " | ".join(cells)
                     + f" | {row['ratée (seuil réglé) par']} | {row['acceptée (tri 3 issues) par']} |")
    seuils = ", ".join(f"{i['name']} {i['threshold']:.4f}" for i in infos.values())
    (OUT_DIR / "tableau.md").write_text(
        "Tableau — P(défaut) de chaque modèle pour les pièces défectueuses ratées par au moins un modèle "
        "(test officiel, 453 défauts).\n"
        f"En gras : P(défaut) sous le seuil réglé (pièce acceptée en tri binaire). Seuils : {seuils}.\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
