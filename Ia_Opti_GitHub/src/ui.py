"""Éléments d'interface communs aux pages Prédiction et Tri d'un lot."""
from pathlib import Path

import streamlit as st

from src.repositories.artifacts import ModelBundle, list_models, load_model_bundle
from src.schemas import ACCEPTED, HUMAN_CHECK, REJECTED
from src.services.decision import doubt_bounds, doubt_factor

DECISION_STYLE = {ACCEPTED: ("#1e8e3e", "✅"), REJECTED: ("#d93025", "⛔"), HUMAN_CHECK: ("#e8710a", "👁️")}


@st.cache_resource(max_entries=3, show_spinner="Chargement du modèle…")
def _cached_bundle(path: str, modified: float) -> ModelBundle:
    return load_model_bundle(Path(path))


def get_bundle(path: Path) -> ModelBundle:
    return _cached_bundle(str(path), path.stat().st_mtime)


def model_and_settings() -> tuple[Path, ModelBundle, float, float]:
    """Choix du modèle + curseurs seuil et marge (barre latérale), initialisés depuis les métadonnées."""
    models = list_models()
    if not models:
        st.info("Aucun modèle disponible. Entraînez-en un d’abord.")
        st.stop()
    path = st.sidebar.selectbox("Modèle", models, format_func=lambda p: p.name)
    bundle = get_bundle(path)
    meta = bundle.metadata
    st.sidebar.markdown("**Réglage du tri**")
    # Une clé par modèle : changer de modèle repart de SON seuil enregistré.
    threshold = st.sidebar.slider("Seuil de tri", 0.0, 1.0, float(meta["threshold"]), 0.005, format="%.3f",
                                  key=f"seuil_{path.name}",
                                  help="Rejet si P(défaut) ≥ seuil. Plus bas = plus sévère.")
    saved_factor = doubt_factor(meta)
    factor = st.sidebar.slider("Facteur de doute", 1.0, 5.0, saved_factor, 0.1, key=f"facteur_{path.name}",
                               help="Contrôle humain si la cote de défaut P/(1−P) est entre cote(seuil) ÷ facteur "
                                    "et cote(seuil) × facteur. 1 = pas de zone de doute.")
    st.sidebar.caption(f"Valeurs enregistrées : seuil {meta['threshold']:.3f} "
                       f"(rappel visé {meta.get('target_recall', 0.995):.1%}), facteur {saved_factor:.1f}")
    low, high = doubt_bounds(threshold, factor)
    st.sidebar.caption(f"Accepté si P < {low:.3f} · contrôle humain entre {low:.3f} et {high:.3f} · "
                       f"rejet si P ≥ {high:.3f}")
    return path, bundle, threshold, factor


def decision_banner(decision: str, p_defect: float) -> None:
    color, icon = DECISION_STYLE[decision]
    st.markdown(f"<div style='background:{color};color:white;padding:1.2rem;border-radius:0.6rem;"
                f"text-align:center;font-size:2.2rem;font-weight:700'>{icon} {decision}</div>"
                f"<p style='text-align:center;font-size:1.2rem;margin-top:0.5rem'>P(défaut) = "
                f"<b>{p_defect:.3f}</b></p>", unsafe_allow_html=True)
