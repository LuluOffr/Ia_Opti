import hashlib
import io

import streamlit as st

from src.services.decision import decide, doubt_bounds, true_label_from_filename
from src.theme import page_header, section
from src.ui import decision_banner, get_bundle, model_and_settings, show_detection, show_localization

page_header("Contrôle", "Contrôle d’une pièce",
            "Déposez une photo de la pièce, vue de dessus. Le verdict tombe en quelques instants.")
path, bundle, threshold, margin = model_and_settings()
meta = bundle.metadata
st.caption(f"Modèle : {meta['architecture']} · classe défaut : {meta['defect_class']}")

uploaded = st.file_uploader("Photo de la pièce (vue de dessus)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if not uploaded:
    st.info("Déposez une image, par ex. `cast_def_0_1059.jpeg` du dossier test Kaggle. "
            "Bougez ensuite les curseurs de la barre latérale pour voir l’effet du réglage du tri.")
    st.stop()


@st.cache_data(max_entries=50, show_spinner="Analyse de la pièce…")
def analyse(model_path: str, modified: float, digest: str, _data: bytes, name: str) -> float:
    """P(défaut), calculée une seule fois par image : les curseurs ne relancent pas le modèle."""
    from pathlib import Path

    from src.services.prediction import inspect_image

    source = io.BytesIO(_data)
    source.name = name
    return inspect_image(get_bundle(Path(model_path)), source).p_defect


def as_upload(data: bytes, name: str) -> io.BytesIO:
    source = io.BytesIO(data)
    source.name = name
    return source


try:
    data = uploaded.getvalue()
    digest = hashlib.sha1(data).hexdigest()
    p = analyse(str(path), path.stat().st_mtime, digest, data, uploaded.name)
except Exception as exc:
    st.error(f"Échec de l’analyse : {exc}")
    st.stop()

decision = decide(p, threshold, margin)
decision_banner(decision, p, *doubt_bounds(threshold, margin))

true_label = true_label_from_filename(uploaded.name, meta["classes"], meta["defect_class"])
if true_label is None:
    st.caption("Vraie classe inconnue (non déduite du nom du fichier).")
else:
    is_defect = true_label == meta["defect_class"]
    if decision == "CONTRÔLE HUMAIN":
        st.warning(f"Vraie classe : {true_label} — envoyée en contrôle humain.")
    elif is_defect == (decision == "REJET"):
        st.success(f"Vraie classe : {true_label} — décision correcte.")
    elif is_defect:
        st.error(f"Vraie classe : {true_label} — pièce défectueuse ACCEPTÉE (erreur grave).")
    else:
        st.error(f"Vraie classe : {true_label} — bonne pièce rejetée.")

section("Où le modèle voit-il un défaut ?", "carte de chaleur et zones encadrées")
try:
    show_localization(path, bundle, as_upload(data, uploaded.name), digest, "prediction")
except Exception as exc:
    st.error(f"Carte de localisation indisponible : {exc}")
try:
    show_detection(as_upload(data, uploaded.name), "prediction")
except Exception as exc:
    st.error(f"Détection indisponible : {exc}")
