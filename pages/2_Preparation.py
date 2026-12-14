from pathlib import Path

import streamlit as st

from src.config import DEFAULT_CROP, SEED, VALIDATION_RATIO
from src.repositories.workspace import load_prepared, load_source
from src.schemas import CropConfig
from src.services import jobs
from src.services.preprocessing import prepare_dataset, preview_image
from src.theme import page_header

page_header("Atelier IA · Étape 2", "Préparation",
            "Découpez le dataset en jeux d’entraînement, de validation et de test.")
summary = load_source()
if not summary:
    st.info("Importez d’abord un dataset dans la page Données.")
    st.stop()

has_split = summary.get("layout") == "split"
if has_split:
    st.write(f"Le **test officiel** est gardé complet ; la **validation** ({VALIDATION_RATIO:.0%} du train, "
             "tirage reproductible) sert à régler le seuil de tri.")
else:
    st.write("Pas de découpage fourni : les images sont réparties en 70 % train / 15 % validation / 15 % test.")

max_per_class = st.number_input(
    "Images max par classe pour l’entraînement", min_value=1, value=None, step=50, placeholder="vide = tout",
    help="Tire au hasard un sous-ensemble du train (seed fixe) pour entraîner vite sur un PC sans GPU. "
         "La validation et le test restent complets.")
sample_seed = st.number_input(
    "Seed du tirage des images d’entraînement", min_value=0, value=SEED, step=1, disabled=not max_per_class,
    help="Change QUELLES images sont tirées pour l’entraînement (si « images max par classe » est rempli). "
         f"La validation et le test ne changent pas (toujours tirés avec la seed {SEED}). "
         f"{SEED} = tirage historique.")

use_crop = st.sidebar.checkbox("Recadrer les images", value=False,
                               help="Utile seulement si les photos ont des bords parasites (inutile pour Kaggle).")
crop = None
if use_crop:
    crop = CropConfig(**{key: st.sidebar.slider(f"Recadrage {key}", 0.0, 0.4, float(DEFAULT_CROP[key]), 0.01)
                         for key in ("haut", "bas", "gauche", "droite")})
    left, right = st.columns(2)
    try:
        before, after = preview_image(Path(summary["sample"]), crop)
        left.image(before, caption="Avant", width="stretch")
        right.image(after, caption="Après", width="stretch")
    except Exception as exc:
        st.error(str(exc))
st.write(f"{summary['total']} images · {len(summary['classes'])} classes")

busy = jobs.is_running()
if busy:
    st.warning("Un entraînement est en cours : la préparation est désactivée.")
if st.button("Créer les jeux train / validation / test", type="primary", disabled=busy):
    try:
        with st.spinner("Copie et découpage des images (une à deux minutes pour le dataset complet)…"):
            prepare_dataset(summary, crop, int(max_per_class) if max_per_class else None,
                            sample_seed=int(sample_seed))
    except Exception as exc:
        st.error(str(exc))

manifest = load_prepared()
if manifest:
    limit = manifest.get("max_per_class")
    drawn = f" (seed du tirage {manifest.get('sample_seed') or SEED})" if limit else ""
    st.success("Découpage disponible" + (f" — entraînement limité à {limit} images par classe{drawn}."
                                         if limit else "."))
    st.caption(f"Recadrage appliqué : {manifest['crop'] or 'aucun'}")
    st.dataframe([{"Classe": c, **counts} for c, counts in manifest["recap"].items()], hide_index=True)
