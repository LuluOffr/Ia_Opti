import hashlib
import io

import streamlit as st

from src.services.decision import decide, true_label_from_filename
from src.ui import decision_banner, get_bundle, model_and_settings

st.title("5 · Contrôle d’une pièce")
path, bundle, threshold, margin = model_and_settings()
meta = bundle.metadata
st.caption(f"Modèle : {meta['architecture']} · classe défaut : {meta['defect_class']}")

uploaded = st.file_uploader("Photo de la pièce (vue de dessus)", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
if not uploaded:
    st.info("Déposez une image, par ex. `cast_def_0_1059.jpeg` du dossier test Kaggle. "
            "Bougez ensuite les curseurs de la barre latérale pour voir l’effet du réglage du tri.")
    st.stop()


@st.cache_data(max_entries=50, show_spinner="Analyse de la pièce…")
def analyse(model_path: str, modified: float, digest: str, _data: bytes, name: str) -> dict:
    """P(défaut) et Grad-CAM, calculés une seule fois par image : les curseurs ne relancent pas le modèle."""
    from pathlib import Path

    from src.services.prediction import inspect_image

    current = get_bundle(Path(model_path))
    source = io.BytesIO(_data)
    source.name = name
    result = {"p": inspect_image(current, source).p_defect, "overlay": None, "image": None}
    if not current.is_yolo:
        from src.services.gradcam import gradcam, overlay

        image, heatmap, _ = gradcam(current, source)
        result.update(image=image, overlay=overlay(image, heatmap))
    return result


try:
    data = uploaded.getvalue()
    result = analyse(str(path), path.stat().st_mtime, hashlib.sha1(data).hexdigest(), data, uploaded.name)
except Exception as exc:
    st.error(f"Échec de l’analyse : {exc}")
    st.stop()

p = result["p"]
decision = decide(p, threshold, margin)
decision_banner(decision, p)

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

left, right = st.columns(2)
if result["overlay"] is not None:
    left.image(result["image"], caption="Image vue par le modèle (224×224)", width="stretch")
    right.image(result["overlay"], caption="Grad-CAM : en rouge, les zones qui font monter P(défaut)",
                width="stretch")
else:
    uploaded.seek(0)
    left.image(uploaded, caption="Image analysée", width="stretch")
    right.info("Grad-CAM non disponible pour YOLO : seule la décision est affichée.")
