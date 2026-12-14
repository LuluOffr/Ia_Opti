import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ROOT_DIR
from src.services.detection import (candidates_dir, dataset_status, det_dir, detection_job, detector_info,
                                    latest_detector, start_detection_training)
from src.theme import page_header

page_header("Atelier IA", "Annotation assistée",
            "Préparez des cadres candidats, validez-les, puis entraînez un détecteur qui donne le type de défaut.")
st.write("Objectif : passer de « la pièce est-elle bonne ? » à « **où** est le défaut, et **lequel** ? ». "
         "Le dataset ne contient aucun cadre : l’équipe les dessine, l’IA propose seulement des candidats.")
st.warning("Les cadres automatiques (PatchCore ou Grad-CAM) ne sont **jamais** la vérité : ils servent à gagner "
           "du temps. Seules les annotations corrigées et validées par l’équipe sont utilisées.")

# ---------- 1. candidats ----------
st.subheader("1. Exporter les cadres candidats")
st.caption("≈ 200 images défectueuses d’entraînement et ≈ 50 du test officiel, plus quelques pièces bonnes "
           "(aucun cadre attendu). Formats : YOLO (Roboflow), COCO et Label Studio. Guide : "
           "`rapport/guide_annotation.md`.")
c1, c2, c3 = st.columns(3)
n_train = c1.number_input("Images d’entraînement", 20, 1000, 200, 10)
n_test = c2.number_input("Images de test", 10, 200, 50, 5)
source = c3.selectbox("Source des cadres", ["auto", "patchcore", "gradcam"],
                      help="auto = PatchCore s’il existe un modèle PatchCore, sinon Grad-CAM (ResNet50).")
if st.button("Générer les cadres candidats"):
    with st.spinner("Calcul des cartes et des cadres (une à deux minutes)…"):
        run = subprocess.run([sys.executable, "-m", "tests.preannotate", "--train", str(n_train), "--test",
                              str(n_test), "--source", source], cwd=ROOT_DIR, capture_output=True, text=True,
                             encoding="utf-8", errors="replace")
    (st.success if run.returncode == 0 else st.error)(run.stdout[-1500:] or run.stderr[-1500:])
candidates = candidates_dir()
if (candidates / "split.json").is_file():
    st.caption(f"Candidats disponibles dans `{candidates}`.")
    previews = sorted((candidates / "apercu").glob("*.png"))[:4]
    if previews:
        cols = st.columns(len(previews))
        for col, path in zip(cols, previews):
            col.image(str(path), caption=f"{path.stem} (candidats)", width="stretch")

# ---------- 2. import ----------
st.subheader("2. Importer les annotations validées")
st.caption("Export **YOLO** de Roboflow ou de Label Studio (ZIP contenant images/, labels/ et data.yaml ou "
           "classes.txt). Les images du test officiel vont en test ; les autres sont réparties en train / "
           "validation (85 / 15).")
archive = st.file_uploader("Archive ZIP des annotations", type=["zip"])
folder = st.text_input("… ou dossier local de l’export", placeholder=r"C:\...\export_yolo")
if st.button("Importer", disabled=not (archive or folder)):
    from src.services.detection import import_annotations

    try:
        summary = import_annotations(archive.getvalue() if archive else Path(folder.strip().strip('"')))
        st.success(f"Import terminé dans `{det_dir()}`.")
    except Exception as exc:
        st.error(f"Échec de l’import : {exc}")
status = dataset_status()
if status:
    if (det_dir() / "FACTICE.txt").is_file():
        st.error("ATTENTION : annotations FACTICES (essai technique), résultats sans valeur.")
    st.dataframe(pd.DataFrame({split: {"images": info["images"], **info["cadres"]}
                               for split, info in status["splits"].items()}).T, width="stretch")
    if status["splits"]["train"]["cadres"].get("a_classer"):
        st.warning("Des cadres sont encore « a_classer » : choisissez leur type dans l’outil d’annotation.")

# ---------- 3. entraînement ----------
st.subheader("3. Entraîner la détection (YOLO11n)")
job = detection_job()
epochs = st.slider("Nombre maximal d’époques", 10, 200, 50, 10)
if st.button("Lancer l’entraînement", type="primary", disabled=not status or job["status"] == "running"):
    try:
        start_detection_training(int(epochs))
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))


@st.fragment(run_every=3)
def follow() -> None:
    state = detection_job()
    if state["status"] != "running":
        st.rerun()
    st.info(f"{state['message']} · {int(state.get('seconds', 0))} s")


if job["status"] == "running":
    follow()
elif job["status"] == "failed":
    st.error(f"Échec : {job['error']}")

detector = latest_detector()
if detector:
    info = detector_info(detector)
    test = info["test"]
    st.markdown(f"**Modèle de détection actuel** : `{detector.name}` ({info['device']}, "
                f"{info['training_seconds'] / 60:.1f} min)")
    if info.get("annotations_factices"):
        st.error("Ce modèle a été entraîné sur des annotations FACTICES : résultats sans valeur.")
    m1, m2, m3 = st.columns(3)
    m1.metric("mAP50 (test)", f"{test['mAP50']:.3f}", help="Qualité des cadres quand un recouvrement de 50 % "
                                                             "avec le cadre humain suffit (1 = parfait).")
    m2.metric("mAP50-95 (test)", f"{test['mAP50-95']:.3f}", help="Même mesure, plus exigeante sur la précision "
                                                                   "des contours du cadre.")
    m3.metric("Rappel moyen (test)", f"{test['rappel']:.1%}", help="Part des défauts annotés retrouvés.")
    if test["par_classe"]:
        st.dataframe(pd.DataFrame(test["par_classe"]).T.style.format("{:.3f}"), width="stretch")
    st.caption("Mesures sur les images de test annotées à la main. Les cadres et le type s’affichent ensuite "
               "dans les pages Prédiction et Tri d’un lot.")
