"""Matériel pour le rapport -> rapport/.

    .\\.venv\\Scripts\\python.exe -m tests.make_report [--gradcam-model resnet50_20261124_105318.keras]

- comparaison_modeles.csv / .md : tableau de comparaison (tous les modèles évalués sur le test actuel)
  et moyenne ± écart-type par architecture ;
- courbes/<modèle>.png : courbes d'apprentissage (accuracy et perte, entraînement / validation) ;
- confusion/<modèle>.png : matrices de confusion sur le test (seuil réglé et seuil 0,5) ;
- gradcam/*.png : exemples de Grad-CAM (bonnes détections et erreurs).
Les captures de l'app sont faites à part : python -m tests.capture_pages.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import PREPARED_DIR, ROOT_DIR  # noqa: E402
from src.repositories.artifacts import list_models, load_evaluation, load_metadata, load_model_bundle  # noqa: E402
from src.repositories.workspace import load_prepared, same_split  # noqa: E402
from src.services.comparison import (DOUBTFUL_LABELS, choose_vote_rule, row_without,  # noqa: E402
                                     summary_by_architecture, vote_models, vote_row)
from src.services.decision import decide  # noqa: E402
from src.services.evaluation import comparison_row  # noqa: E402

OUT = ROOT_DIR / "rapport"


def label(path: Path, meta: dict) -> str:
    """Nom lisible : « ResNet50 · 400 img/classe · seed 1 (resnet50_20261214_131456) »."""
    per_class = meta.get("max_per_class")
    size = f"{per_class} img/classe" if per_class else "dataset complet"
    device = " · GPU" if str(meta.get("training_device", "")).startswith("GPU") else ""
    seed = meta.get("train_seed", meta.get("seed"))
    return f"{meta['architecture']}{device} · {size} · seed {seed}"


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:g}".replace(".", ",")
        return str(value)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def data_quantity(table: pd.DataFrame) -> list[str]:
    """Section « effet de la quantité de données » : seed 42, 400 images par classe contre dataset complet."""
    metrics = ["Défauts acceptés", "Bonnes pièces rejetées", "% contrôle humain", "AUC", "Durée entraînement (min)"]
    rows = []
    for arch in ("YOLO11n-cls", "MobileNetV2", "ResNet50", "VGG16"):
        runs = table[(table["Architecture"] == arch) & (table["Seed"] == 42)]
        if arch == "YOLO11n-cls":  # même appareil des deux côtés
            runs = runs[runs["Appareil entraînement"].str.startswith("GPU")]
        small, full = runs[runs["Images/classe (max)"] == 400], runs[runs["Images/classe (max)"] == "toutes"]
        if small.empty or full.empty:
            continue
        seeds = table[(table["Architecture"] == arch) & (table["Images/classe (max)"] == 400)]
        if arch == "YOLO11n-cls":
            seeds = seeds[seeds["Appareil entraînement"].str.startswith("GPU")]
        row = {"Architecture": arch}
        for metric in metrics:
            before, after = small.iloc[0][metric], full.iloc[0][metric]
            spread = (f" ({seeds[metric].min():g} à {seeds[metric].max():g})" if len(seeds) > 1
                      and metric != "Durée entraînement (min)" else "")
            row[f"{metric} 800 → {full.iloc[0]['Images entraînement']}"] = \
                f"{before:g}{spread} → {after:g}".replace(".", ",")
        rows.append(row)
    if not rows:
        return []
    return ["### Effet de la quantité de données", "",
            "Tableau 2 bis — Même architecture et même seed (42), entraînée sur 400 images par classe (800 images) "
            "puis sur tout le train Kaggle (5 638 images) ; validation et test identiques. Entre parenthèses, "
            "l'étendue sur les 4 seeds à 400 images par classe, quand elle existe.", "",
            markdown_table(pd.DataFrame(rows)), "",
            "Avec toutes les images, les **bonnes pièces rejetées** et la **part de contrôle humain** baissent "
            "nettement pour les 4 architectures, et sortent de la plage observée entre seeds (ResNet50, YOLO). "
            "Les **défauts acceptés**, eux, ne changent pas de façon mesurable (0 ou 1 pièce d'écart sur 453, "
            "l'ordre de la variation entre seeds). Prudence : un seul entraînement par architecture sur le "
            "dataset complet ; il faudrait plusieurs seeds pour chiffrer le gain. L'entraînement est environ "
            "4 fois plus long.", ""]


def comparison(models: list[Path]) -> pd.DataFrame:
    rows = [row for row in (comparison_row(p) for p in models) if row]
    table = pd.DataFrame(rows).sort_values(["Architecture", "Images entraînement", "Seed"])
    table.to_csv(OUT / "comparaison_modeles.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    summary = summary_by_architecture(table)
    summary.to_csv(OUT / "comparaison_par_architecture.csv", index=False, sep=";", encoding="utf-8-sig")
    keep = ["Modèle", "Architecture", "Images entraînement", "Seed", "Seed tirage", "Appareil entraînement",
            "Durée entraînement (min)", "Seuil", "Accuracy (seuil 0,5)", "AUC", "Défauts acceptés",
            "Bonnes pièces rejetées", "Défauts acceptés (tri 3 issues)", "% contrôle humain", "Débit (pièces/s)",
            "Taille (Mo)"]
    short = table[[c for c in keep if c in table]].assign(
        Modèle=table["Modèle"].str.replace(r"\.(keras|pt)$", "", regex=True),
        **{"Appareil entraînement": table["Appareil entraînement"].str.split(" ").str[0]})
    text = ["# Tableau de comparaison des modèles", "",
            "Tableau 1 — Résultats sur le test officiel (715 pièces : 453 défectueuses, 262 bonnes). Seuil réglé "
            "sur la validation (rappel visé 99,5 %), facteur de doute 2. « Défauts acceptés » = pièces "
            "défectueuses qui partiraient chez le client (l'erreur la plus grave).", "", markdown_table(short), ""]
    if not summary.empty:
        text += ["Tableau 2 — Moyenne ± écart-type par architecture (mêmes réglages, seeds différentes : tirage "
                 "des images d'entraînement, initialisation, augmentation, ordre des lots).", "",
                 markdown_table(summary), ""]
        yolo = table[(table["Architecture"] == "YOLO11n-cls") & (table["Images/classe (max)"] == 400)
                     & table["Appareil entraînement"].str.startswith("GPU")].sort_values("Seed")
        if len(yolo) > 1:
            detail = ", ".join(f"seed {s} : {g} bonnes rejetées (seuil {t:.3f})" for s, g, t in
                               zip(yolo["Seed"], yolo["Bonnes pièces rejetées"], yolo["Seuil"]))
            text += ["### À retenir : YOLO11n-cls est instable sur les bonnes pièces rejetées", "",
                     f"Selon la seed, YOLO rejette de **{yolo['Bonnes pièces rejetées'].min()} à "
                     f"{yolo['Bonnes pièces rejetées'].max()} bonnes pièces** sur 262 ({detail}).", "",
                     "Explication simple : YOLO est très sûr de lui. Presque toutes les pièces défectueuses de la "
                     "validation ont P(défaut) proche de 1 (médiane 1,0), sauf deux ou trois (seed 42 : 0,0029, "
                     "0,0032, 0,0042). Le seuil réglé pour en détecter 99,5 % se cale sur ces quelques défauts les "
                     "moins nets, et il tombe donc **très bas** (0,001 à 0,04). "
                     "À ce niveau, il suffit d'un petit changement d'entraînement pour que beaucoup de bonnes pièces, "
                     "dont P(défaut) vaut 0,001 ou 0,01, passent d'un côté ou de l'autre du seuil. Le seuil dépend "
                     "de 1 ou 2 images de validation, d'où l'instabilité. Les modèles Keras ont des seuils plus "
                     "élevés (0,1 à 0,2) et varient beaucoup moins (ResNet50 : 21 à 39).", "",
                     "Conséquence : un seul entraînement de YOLO ne suffit pas pour annoncer un taux de rebut. Il "
                     "faut entraîner plusieurs seeds, ou régler le seuil sur une validation plus grande.", ""]

    text += data_quantity(table)

    # Vote entre modèles et résultats sans la pièce probablement mal étiquetée.
    voters = vote_models(models)
    columns = ["Défauts acceptés", "Bonnes pièces rejetées", "Défauts acceptés (tri 3 issues)", "% contrôle humain",
               "Pièces de test"]
    rows = []
    for path in models:
        meta = load_metadata(path)
        name = f"{path.stem}"
        rows.append({"Modèle": name, "Architecture": meta["architecture"],
                     **{f"{c} (avec 150)": v for c, v in row_without(path, set()).items() if c in columns[:4]},
                     **{f"{c} (sans 150)": v for c, v in row_without(path).items() if c in columns[:4]}})
    rule = None
    if len(voters) >= 3:
        try:
            rule = choose_vote_rule(voters)
        except ValueError as exc:
            print(f"vote : {exc}")
    for k in ([rule["k"]] if rule else [2]):
        with_all, without = vote_row(voters, k), vote_row(voters, k, DOUBTFUL_LABELS)
        rows.append({"Modèle": f"**Vote {k}/{len(voters)}**", "Architecture": "Vote",
                     **{f"{c} (avec 150)": with_all[c] for c in columns[:4]},
                     **{f"{c} (sans 150)": without[c] for c in columns[:4]}})
    robust = pd.DataFrame(rows).sort_values(["Architecture", "Modèle"])
    robust.to_csv(OUT / "comparaison_avec_sans_150.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    text += ["Tableau 3 — Résultats avec et sans la pièce `cast_def_0_150` (715 puis 714 pièces de test). Cette pièce "
             "est ratée par presque tous les modèles et aucun défaut n'y est visible : il s'agit **probablement "
             "d'une erreur d'étiquette** (pas d'expert métier pour le confirmer, elle reste donc dans le test "
             "officiel). Les lignes « Vote k/4 » rejettent une pièce si au moins k des 4 modèles de référence "
             f"({', '.join(p.stem for p in voters)}) la rejettent, chacun avec son propre seuil ; calcul fait à "
             "partir des scores enregistrés, sans réentraîner.", "", markdown_table(robust), ""]
    if rule:
        text += [f"Tableau 4 — **Choix de la règle de vote sur la VALIDATION** (jamais sur le test), avec le même "
                 f"critère que les seuils : rappel des défauts ≥ "
                 f"{str(round(100 * rule['target_recall'], 1)).replace('.', ',')} % en validation, puis le "
                 f"moins de bonnes pièces rejetées. Règle retenue : **Vote {rule['k']}/{len(voters)}**. Le résultat "
                 "sur le test (tableau 3) est donc une mesure honnête.", "",
                 markdown_table(pd.DataFrame(rule["table"]).assign(
                     **{"rappel validation": lambda d: (100 * d["rappel validation"]).round(2).astype(str) + " %"})),
                 ""]
    text += ["Figure — comparaison qualitative des cadres Grad-CAM et PatchCore sur les mêmes images : "
             "`rapport/localisation/gradcam_vs_patchcore.png` (python -m tests.compare_localization).", ""]
    (OUT / "comparaison_modeles.md").write_text("\n".join(text), encoding="utf-8")
    print(f"tableau : {len(table)} modèles")
    return table


def learning_curves(path: Path, meta: dict) -> None:
    history = meta.get("history") or {}
    if not history.get("loss"):
        return
    figure = Figure(figsize=(10, 3.8))
    for i, (keys, title, ylabel) in enumerate(((("accuracy", "val_accuracy"), "Accuracy", "accuracy"),
                                               (("loss", "val_loss"), "Perte (loss)", "perte"))):
        axis = figure.add_subplot(1, 2, i + 1)
        for key, name, style in ((keys[0], "entraînement", "-o"), (keys[1], "validation", "-s")):
            values = history.get(key)
            if values:
                axis.plot(range(1, len(values) + 1), values, style, label=name, markersize=3)
        axis.set(title=title, xlabel="époque", ylabel=ylabel)
        axis.grid(alpha=0.3)
        if axis.get_legend_handles_labels()[0]:
            axis.legend()
    note = " (YOLO : pas d'accuracy d'entraînement mesurée)" if meta.get("format") == "yolo" else ""
    figure.suptitle(f"Courbes d'apprentissage — {label(path, meta)}{note}", fontsize=11)
    figure.tight_layout()
    (OUT / "courbes").mkdir(exist_ok=True)
    figure.savefig(OUT / "courbes" / f"{path.stem}.png", dpi=110)


def confusion(path: Path, meta: dict, result: dict) -> None:
    figure = Figure(figsize=(9, 3.9))
    for i, (key, title) in enumerate((("tuned", f"Seuil réglé ({result['tuned']['threshold']:.3f})"),
                                      ("default", "Seuil 0,5"))):
        axis = figure.add_subplot(1, 2, i + 1)
        sns.heatmap(result[key]["confusion_matrix"], annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis,
                    xticklabels=["OK", "DÉFAUT"], yticklabels=["OK", "DÉFAUT"], annot_kws={"size": 13})
        axis.set(xlabel="Prédiction du modèle", ylabel="Réalité", title=title)
    figure.suptitle(f"Matrices de confusion sur le test (715 pièces) — {label(path, meta)}", fontsize=11)
    figure.text(0.5, 0.01, "Case en bas à gauche : pièces défectueuses acceptées (erreur grave). "
                           "Case en haut à droite : bonnes pièces rejetées.", ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    (OUT / "confusion").mkdir(exist_ok=True)
    figure.savefig(OUT / "confusion" / f"{path.stem}.png", dpi=110)


def gradcam_examples(model_path: Path) -> None:
    """6 exemples : 2 défauts bien rejetés, 1 bonne pièce bien acceptée, 1 défaut raté, 2 bonnes rejetées."""
    from src.services.gradcam import gradcam, overlay

    bundle = load_model_bundle(model_path)
    meta, result = bundle.metadata, load_evaluation(model_path)
    threshold = meta["threshold"]
    scores = pd.DataFrame(result["scores"])
    defects, goods = scores[scores["defaut"]], scores[~scores["defaut"]]
    by_p = defects.sort_values("p_defaut", ascending=False)
    new_series = by_p[by_p["fichier"].str.contains("new__")]
    # Défaut raté : on évite la pièce à l'étiquette douteuse (P ≈ 0, carte peu fiable) s'il y en a une autre.
    missed = defects[(defects["p_defaut"] < threshold)
                     & ~defects["fichier"].isin(DOUBTFUL_LABELS)].sort_values("p_defaut", ascending=False)
    missed = missed if not missed.empty else defects.sort_values("p_defaut")
    worst_goods = goods.sort_values("p_defaut", ascending=False)
    picks = [
        ("bonne_detection", "Bonne détection : défaut rejeté", by_p.iloc[0]),
        ("bonne_detection", "Bonne détection : défaut rejeté", new_series.iloc[0] if not new_series.empty
         else by_p.iloc[1]),
        ("bonne_piece_acceptee", "Bonne pièce acceptée", goods.sort_values("p_defaut").iloc[0]),
        ("erreur_defaut_accepte", "ERREUR : défaut accepté", missed.iloc[0]),
        ("erreur_bonne_rejetee", "ERREUR : bonne pièce rejetée", worst_goods.iloc[0]),
        ("erreur_bonne_rejetee", "ERREUR : bonne pièce rejetée", worst_goods.iloc[1]),
    ]
    folder = OUT / "gradcam"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()  # figures générées par ce script : remplacées à chaque exécution
    for i, (slug, kind, row) in enumerate(picks, 1):
        source = PREPARED_DIR / "test" / row["fichier"]
        image, heatmap, p = gradcam(bundle, source)
        decision = decide(p, threshold, meta.get("doubt_factor", 2.0))
        figure = Figure(figsize=(8, 4.4))
        for j, (picture, caption) in enumerate(((image, "Image (224×224)"),
                                                (overlay(image, heatmap), "Grad-CAM"))):
            axis = figure.add_subplot(1, 2, j + 1)
            axis.imshow(picture)
            axis.set_title(caption, fontsize=10)
            axis.axis("off")
        truth = "défectueuse" if row["defaut"] else "bonne"
        figure.suptitle(f"{kind} — {row['fichier'].split('/')[-1]} (vraie classe : {truth})\n"
                        f"{meta['architecture']} : P(défaut) = {p:.3f}, seuil {threshold:.3f} → {decision}",
                        fontsize=10)
        figure.text(0.5, 0.045, "Rouge : zones qui font monter P(défaut) ; bleu : zones sans influence.",
                    ha="center", fontsize=8)
        figure.text(0.5, 0.012, "Quand P(défaut) est presque nulle, la carte est peu fiable (elle peut pointer le fond).",
                    ha="center", fontsize=8, color="darkred")
        figure.tight_layout(rect=(0, 0.07, 1, 0.9))
        figure.savefig(folder / f"{i}_{slug}_{Path(row['fichier']).stem}.png", dpi=110)
    print(f"Grad-CAM : {len(picks)} exemples ({model_path.name})")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gradcam-model", default="resnet50_20261124_105318.keras")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    manifest = load_prepared()
    models = [p for p in list_models() if same_split(load_evaluation(p), manifest, "test")]
    comparison(models)
    for path in models:
        meta, result = load_metadata(path), load_evaluation(path)
        learning_curves(path, meta)
        confusion(path, meta, result)
    print(f"courbes et matrices : {len(models)} modèles")
    gradcam_examples(ROOT_DIR / "artifacts" / args.gradcam_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
