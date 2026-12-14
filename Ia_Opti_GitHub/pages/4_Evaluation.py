import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.figure import Figure

from src.repositories.artifacts import list_models, load_evaluation, load_metadata, load_model_bundle, save_evaluation
from src.repositories.workspace import load_prepared
from src.config import TARGET_RECALL
from src.schemas import DECISIONS
from src.services.decision import doubt_factor

st.title("4 · Évaluation et comparaison")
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
    figure = Figure(figsize=(4, 3.4))
    axis = figure.add_subplot()
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["OK", "DÉFAUT"],
                yticklabels=["OK", "DÉFAUT"], ax=axis)
    axis.set(xlabel="Prédiction", ylabel="Réalité", title=title)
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
pending = [p for p in models if (load_metadata(p) or {}).get("dataset_id") == manifest["dataset_id"]
           and (load_evaluation(p) or {}).get("dataset_id") != manifest["dataset_id"]]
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
if result and result.get("dataset_id") == manifest["dataset_id"]:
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
    st.warning("Évaluation faite sur une ancienne préparation des données : relancez-la.")

# ---------- Comparaison ----------
st.divider()
st.subheader("Comparaison des modèles")
from src.services.evaluation import comparison_row  # noqa: E402  (scikit-learn chargé seulement ici)

rows = [row for row in (comparison_row(p) for p in models) if row]
if not rows:
    st.caption("Aucun modèle évalué sur la préparation actuelle.")
    st.stop()
table = pd.DataFrame(rows)
st.dataframe(table, hide_index=True)
st.download_button("Exporter le tableau (CSV)", table.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   "comparaison_modeles.csv", "text/csv")

CHARTS = {"Défauts acceptés": "moins = mieux (le plus grave)", "Bonnes pièces rejetées": "moins = mieux",
          "AUC": "plus = mieux", "Accuracy (seuil réglé)": "plus = mieux", "% contrôle humain": "moins = mieux",
          "Débit (pièces/s)": "plus = mieux", "Durée entraînement (min)": "moins = mieux",
          "Taille (Mo)": "moins = mieux"}
measure = st.selectbox("Indicateur à comparer", list(CHARTS), format_func=lambda m: f"{m} ({CHARTS[m]})")
chart = table.assign(Modèle=table["Modèle"].str.replace(r"\.(keras|pt)$", "", regex=True))
st.bar_chart(chart.set_index("Modèle")[measure], horizontal=True, y_label="", x_label=measure)
