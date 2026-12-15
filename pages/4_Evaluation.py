import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

from src.repositories.artifacts import list_models, load_evaluation, load_metadata, load_model_bundle, save_evaluation
from src.repositories.workspace import load_prepared, same_split
from src.config import TARGET_RECALL
from src.schemas import DECISIONS
from src.services.decision import doubt_factor
from src.theme import page_header

page_header("Atelier IA · Étape 4", "Évaluation et comparaison",
            "Mesurez chaque modèle sur le jeu de test et comparez-les côte à côte.")
models = list_models()
manifest = load_prepared()
if manifest is None:
    st.info("Préparez un dataset avant l’évaluation.")
    st.stop()
if not models:
    st.info("Aucun modèle enregistré. Lancez un entraînement d’abord.")
    st.stop()

st.write("Le jeu de **test** n’a jamais été vu pendant l’entraînement ni pendant le réglage du seuil : "
         "ce sont ces chiffres qu’il faut présenter.")


def run_evaluation(path) -> None:
    from src.services.evaluation import evaluate_model

    save_evaluation(path, evaluate_model(load_model_bundle(path)))


def confusion_figure(matrix, title: str) -> Figure:
    # Fond blanc net et textes sombres, assortis au thème clair de l'application.
    text = "#1D1D1F"
    figure = Figure(figsize=(4, 3.4), facecolor="white")
    axis = figure.add_subplot(facecolor="white")
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["OK", "DÉFAUT"],
                yticklabels=["OK", "DÉFAUT"], ax=axis, linewidths=3, linecolor="white",
                annot_kws={"fontsize": 13, "fontweight": "bold"})
    axis.set_xlabel("Prédiction", color=text)
    axis.set_ylabel("Réalité", color=text)
    axis.set_title(title, color=text)
    axis.tick_params(colors=text, length=0)
    figure.tight_layout()
    return figure


selected = st.selectbox("Modèle", models, format_func=lambda p: p.name)
left, right = st.columns(2)
if left.button("Évaluer ce modèle sur le test", type="primary"):
    try:
        with st.spinner("Évaluation en cours…"):
            run_evaluation(selected)
    except Exception as exc:
        st.error(f"Échec de l’évaluation : {exc}")
pending = [p for p in models if same_split(load_metadata(p), manifest, "test")
           and not same_split(load_evaluation(p), manifest, "test")]
if right.button(f"Évaluer tous les modèles non évalués ({len(pending)})", disabled=not pending):
    progress = st.progress(0.0)
    for i, path in enumerate(pending, 1):
        try:
            run_evaluation(path)
        except Exception as exc:
            st.error(f"{path.name} : {exc}")
        progress.progress(i / len(pending), text=path.name)

metadata = load_metadata(selected) or {}
with st.expander("Régler à nouveau le tri de ce modèle (sans réentraîner)"):
    st.caption("Recalcule le seuil sur la validation avec un autre rappel visé et/ou facteur de doute, "
               "puis réévalue sur le test. Le test ne sert jamais à choisir le seuil.")
    r1, r2 = st.columns(2)
    new_recall = r1.slider("Rappel visé", 0.90, 1.00, float(metadata.get("target_recall", TARGET_RECALL)), 0.005,
                           format="%.3f", key=f"recall_{selected.name}")
    new_factor = r2.slider("Facteur de doute", 1.0, 5.0, float(doubt_factor(metadata)), 0.1,
                           key=f"factor_{selected.name}")
    if st.button("Recalculer le seuil et réévaluer"):
        try:
            from src.services.evaluation import evaluate_model, retune_threshold

            with st.spinner("Calcul sur la validation puis le test…"):
                bundle = load_model_bundle(selected)
                retune_threshold(bundle, new_recall, new_factor)
                save_evaluation(selected, evaluate_model(bundle))
            metadata = load_metadata(selected) or {}
            st.cache_resource.clear()  # les pages Prédiction / Lot relisent le nouveau seuil
        except Exception as exc:
            st.error(f"Échec : {exc}")
result = load_evaluation(selected)
if result and same_split(result, manifest, "test"):
    tuned, default, three = result["tuned"], result["default"], result["three_way"]
    st.subheader(f"{metadata.get('architecture')} — {result['n_images']} pièces de test")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy (seuil réglé)", f"{tuned['accuracy']:.1%}")
    c2.metric("AUC", f"{result['auc']:.4f}", help="1 = tri parfait possible ; 0,5 = hasard.")
    c3.metric("Défauts ACCEPTÉS", f"{tuned['defects_accepted']} / {tuned['defects_total']}",
              help="Pièces défectueuses qui partiraient chez le client : l’erreur la plus grave.")
    c4.metric("Débit", f"{result['throughput']:.1f} pièces/s",
              help=f"Calcul sur {result.get('device', 'CPU')}, chargement des images compris.")

    st.markdown("#### Seuil réglé vs seuil 0,5")
    st.dataframe(pd.DataFrame([
        {"Seuil": f"réglé ({tuned['threshold']:.3f})", "Accuracy": f"{tuned['accuracy']:.2%}",
         "Défauts acceptés": tuned["defects_accepted"], "Bonnes pièces rejetées": tuned["good_rejected"],
         "Rappel défauts": f"{tuned['recall_defect']:.2%}"},
        {"Seuil": "0,5 (par défaut)", "Accuracy": f"{default['accuracy']:.2%}",
         "Défauts acceptés": default["defects_accepted"], "Bonnes pièces rejetées": default["good_rejected"],
         "Rappel défauts": f"{default['recall_defect']:.2%}"},
    ]), hide_index=True)
    m1, m2 = st.columns(2)
    m1.pyplot(confusion_figure(tuned["confusion_matrix"], f"Seuil réglé {tuned['threshold']:.3f}"))
    m2.pyplot(confusion_figure(default["confusion_matrix"], "Seuil 0,5"))

    zone = three.get("doubt_zone")
    zone_text = f"zone de doute [{zone[0]:.3f} ; {zone[1]:.3f}]" if zone else "ancienne marge fixe : réévaluez"
    st.markdown(f"#### Tri à trois issues (seuil {three['threshold']:.3f}, {zone_text})")
    st.dataframe(pd.DataFrame(three["by_truth"]).T.reindex(columns=list(DECISIONS))
                 .rename(index={"OK": "Vraies pièces OK", "DÉFAUT": "Vraies pièces défectueuses"}))
    st.caption(f"Part envoyée en contrôle humain : {three['human_share']:.1%} · "
               f"défauts acceptés sans contrôle : {three['defects_accepted']}")
    with st.expander("Rapport détaillé par classe (seuil réglé)"):
        st.dataframe(pd.DataFrame(tuned["report"]).T.style.format(precision=3), width="stretch")
elif result:
    st.warning("Évaluation faite sur un autre jeu de test que le test actuel : elle n’est pas comparable.")

# ---------- Courbes d'apprentissage ----------
st.divider()
st.subheader("Courbes d’apprentissage")
st.caption("Entraînement et validation à chaque époque, lus dans les métadonnées du modèle (`.json`). Un écart qui "
           "se creuse entre les deux courbes signale du sur-apprentissage.")
from src.ui import choose_model  # noqa: E402

curve_path = choose_model(models, container=st.container(), prefix="courbes_")
curve_meta = load_metadata(curve_path) or {}
history = curve_meta.get("history") or {}
st.caption(f"`{curve_path.name}`")
if curve_meta.get("format") == "patchcore" or not history.get("loss"):
    st.info("PatchCore n’a pas d’époques : il n’apprend pas par descente de gradient, il mémorise une seule fois les "
            "caractéristiques des pièces bonnes (banque de patchs). Il n’y a donc pas de courbe d’apprentissage."
            if curve_meta.get("format") == "patchcore" else "Ce modèle n’a pas d’historique d’entraînement enregistré.")
else:
    import altair as alt  # noqa: E402

    SERIES = {"entraînement": "#0A84FF", "validation": "#8944AB"}  # paire validée (daltonisme, contraste)
    rows = [{"Époque": epoch, "Courbe": name, "Mesure": measure, "Valeur": value}
            for measure, keys in (("Accuracy", ("accuracy", "val_accuracy")), ("Perte (loss)", ("loss", "val_loss")))
            for name, key in zip(SERIES, keys)
            for epoch, value in enumerate(history.get(key) or [], start=1)]
    curves = pd.DataFrame(rows)

    def curve_chart(measure: str) -> alt.Chart:
        data = curves[curves["Mesure"] == measure]
        present = [name for name in SERIES if name in set(data["Courbe"])]  # YOLO : pas d'accuracy d'entraînement
        base = alt.Chart(data).encode(
            x=alt.X("Époque:Q", axis=alt.Axis(tickMinStep=1, format="d", grid=False), title="Époque"),
            y=alt.Y("Valeur:Q", scale=alt.Scale(zero=False), title=measure),
            color=alt.Color("Courbe:N", scale=alt.Scale(domain=present, range=[SERIES[n] for n in present]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Courbe", "Époque", alt.Tooltip("Valeur:Q", format=".4f")])
        # Fond transparent : le cadre arrondi du thème sert de fond (sinon le fond du graphique déborde du cadre).
        return (base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=64)).properties(
            title=measure, height=280).configure(background="transparent").configure_view(strokeWidth=0)

    left, right = st.columns(2)
    left.altair_chart(curve_chart("Accuracy"), width="stretch")
    right.altair_chart(curve_chart("Perte (loss)"), width="stretch")
    if curve_meta.get("format") == "yolo":
        st.caption("YOLO11n-cls : Ultralytics ne mesure pas l’accuracy sur l’entraînement, seule la validation est "
                   "tracée à gauche.")
    with st.expander("Valeurs par époque (tableau)"):
        st.dataframe(curves.pivot_table(index="Époque", columns=["Mesure", "Courbe"], values="Valeur").round(4),
                     width="stretch")

# ---------- Comparaison ----------
st.divider()
st.subheader("Comparaison des modèles")
from src.services.evaluation import comparison_row  # noqa: E402  (scikit-learn chargé seulement ici)

st.caption("Tous les modèles évalués sur le **même jeu de test** (même empreinte) sont comparés, même s’ils "
           "viennent de préparations différentes (autre nombre d’images d’entraînement, autre seed).")
rows = [row for row in (comparison_row(p) for p in models) if row]
# Ordre stable partout (indépendant des dates de fichiers, qui changent dans un clone) : architecture, seed, nom.
rows.sort(key=lambda r: (str(r["Architecture"]).lower(),
                         r["Seed"] if isinstance(r["Seed"], (int, float)) else float("inf"), r["Modèle"]))
if not rows:
    st.caption("Aucun modèle évalué sur le test actuel.")
    st.stop()
table = pd.DataFrame(rows)
from src.services.comparison import choose_vote_rule, vote_models, vote_row  # noqa: E402

voters = vote_models(models)
vote_k, rule_origin = 2, "règle par défaut (scores de validation non enregistrés)"
if len(voters) >= 3:
    try:
        vote_k = choose_vote_rule(voters)["k"]
        rule_origin = "règle choisie sur la VALIDATION (rappel visé 99,5 %, le moins de bonnes pièces rejetées)"
    except ValueError:
        pass
    vote = vote_row(voters, vote_k)
    vote["Modèle"] = f"Vote {vote_k}/{len(voters)}"
    table = pd.concat([table, pd.DataFrame([vote]).drop(columns=["Pièces de test"])], ignore_index=True)
st.dataframe(table, hide_index=True, height="content")  # toutes les lignes visibles
if len(voters) >= 3:
    st.caption(f"« Vote {vote_k}/{len(voters)} » ({rule_origin}) : pièce rejetée si au moins {vote_k} des modèles "
               f"{', '.join(p.name for p in voters)} la rejettent (chacun avec son seuil). Calculé à partir des "
               f"scores enregistrés, sans réentraîner. Tri à 3 issues : contrôle humain si rejets + contrôles "
               f"humains atteignent {vote_k}.")
st.download_button("Exporter le tableau (CSV)", table.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   "comparaison_modeles.csv", "text/csv")

from src.services.comparison import summary_by_architecture  # noqa: E402

summary = summary_by_architecture(table)
if not summary.empty and (summary["Entraînements"] > 1).any():
    st.markdown("#### Moyenne ± écart-type par architecture (mêmes réglages, seeds différentes)")
    st.dataframe(summary, hide_index=True, height="content")
    st.caption("L’écart-type montre la variation due au seul hasard de l’entraînement (seed). Un écart entre "
               "deux architectures plus petit que cette variation n’est pas significatif : avec 453 défauts en "
               "test, 1 ou 2 pièces d’écart ne suffisent pas à classer deux modèles.")

CHARTS = {"Défauts acceptés": "moins = mieux (le plus grave)", "Bonnes pièces rejetées": "moins = mieux",
          "AUC": "plus = mieux", "Accuracy (seuil réglé)": "plus = mieux", "% contrôle humain": "moins = mieux",
          "Débit (pièces/s)": "plus = mieux", "Durée entraînement (min)": "moins = mieux",
          "Taille (Mo)": "moins = mieux"}
measure = st.selectbox("Indicateur à comparer", list(CHARTS), format_func=lambda m: f"{m} ({CHARTS[m]})")
chart = table.assign(Modèle=table["Modèle"].str.replace(r"\.(keras|pt)$", "", regex=True))
st.bar_chart(chart.set_index("Modèle")[measure], horizontal=True, y_label="", x_label=measure)
