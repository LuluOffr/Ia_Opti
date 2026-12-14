from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import IMAGE_EXTENSIONS
from src.schemas import ACCEPTED, DECISIONS, HUMAN_CHECK, REJECTED
from src.services.decision import decide_many, true_label_from_filename
from src.services.imaging import display_name
from src.ui import model_and_settings
from src.theme import page_header

page_header("Contrôle", "Tri d’un lot",
            "Envoyez plusieurs images ou un dossier : chaque pièce est triée, le lot est résumé.")
st.write("Simulation de la ligne de contrôle : toutes les pièces du lot sont analysées et triées.")
path, bundle, threshold, margin = model_and_settings()
meta = bundle.metadata

upload_tab, folder_tab = st.tabs(["Envoyer des images", "Dossier local"])
sources: list = []
with upload_tab:
    files = st.file_uploader("Images du lot", type=[e.strip(".") for e in IMAGE_EXTENSIONS],
                             accept_multiple_files=True)
    if files and st.button("Trier ces images", type="primary"):
        sources = list(files)
with folder_tab:
    folder = st.text_input("Chemin du dossier (sous-dossiers inclus)",
                           placeholder=r"C:\...\casting_data\casting_data\test")
    if folder and st.button("Trier le dossier", type="primary"):
        root = Path(folder.strip().strip('"'))
        if not root.is_dir():
            st.error("Ce dossier n’existe pas.")
        else:
            sources = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
            if not sources:
                st.error("Aucune image trouvée.")

if sources:
    from src.services.prediction import inference_device, inspect_batch

    try:
        with st.spinner(f"Analyse de {len(sources)} pièces…"):
            run = inspect_batch(bundle, sources, threshold, margin)
        st.session_state["lot"] = {
            "model": path.name, "files": [display_name(s) for s in sources], "device": inference_device(bundle),
            "p": run["p_defect"].tolist(), "seconds": run["seconds"], "throughput": run["throughput"],
            # Pour revoir la localisation d'une pièce : chemins (dossier) ou contenu des fichiers envoyés.
            "sources": [str(s) if isinstance(s, Path) else None for s in sources],
            "data": {display_name(s): s.getvalue() for s in sources if not isinstance(s, Path)}}
        from src.services.detection import detect, dominant_type, latest_detector

        detector = latest_detector()
        if detector is not None:
            with st.spinner("Détection du type de défaut…"):
                st.session_state["lot"]["types"] = [dominant_type(b) for b in detect(detector, sources)]
                st.session_state["lot"]["detector"] = detector.name
    except Exception as exc:
        st.error(f"Échec du tri : {exc}")

lot = st.session_state.get("lot")
if not lot or lot["model"] != path.name:
    st.stop()

# Les décisions sont recalculées à partir des P(défaut) : les curseurs agissent immédiatement.
decisions = decide_many(lot["p"], threshold, margin)
table = pd.DataFrame({"fichier": lot["files"], "p_defaut": [round(p, 4) for p in lot["p"]], "decision": decisions})
if lot.get("types"):
    # Type le plus probable d'après la détection YOLO, affiché seulement pour les pièces non acceptées.
    table["type_defaut_dominant"] = [t if d != ACCEPTED else "" for t, d in zip(lot["types"], decisions)]
truth = [true_label_from_filename(f, meta["classes"], meta["defect_class"]) for f in lot["files"]]
if any(truth):
    table["vraie_classe"] = truth

    def verdict(row) -> str:
        if row["vraie_classe"] is None:
            return ""
        if row["decision"] == HUMAN_CHECK:
            return "contrôle humain"
        is_defect = row["vraie_classe"] == meta["defect_class"]
        if is_defect and row["decision"] == ACCEPTED:
            return "DÉFAUT ACCEPTÉ"
        if not is_defect and row["decision"] == REJECTED:
            return "bonne pièce rejetée"
        return "correct"

    table["verdict"] = table.apply(verdict, axis=1)

n = len(table)
counts = {d: int((decisions == d).sum()) for d in DECISIONS}
cols = st.columns(5)
cols[0].metric("Pièces", n)
cols[1].metric("✅ Acceptées", counts[ACCEPTED])
cols[2].metric("⛔ Rejetées", counts[REJECTED])
cols[3].metric("👁️ Contrôle humain", counts[HUMAN_CHECK])
cols[4].metric("Débit", f"{lot['throughput']:.1f} pièces/s",
               help=f"Chargement des images compris, calcul sur {lot.get('device', 'CPU')}.")
st.write(f"**Taux de rebut** : {counts[REJECTED] / n:.1%} · **contrôle humain** : {counts[HUMAN_CHECK] / n:.1%} · "
         f"lot traité en {lot['seconds']:.1f} s (≈ {lot['seconds'] / n * 1000:.0f} ms par pièce ; "
         "un opérateur met plusieurs secondes par pièce).")
if "verdict" in table:
    serious = int((table["verdict"] == "DÉFAUT ACCEPTÉ").sum())
    (st.error if serious else st.success)(f"Pièces défectueuses acceptées (d’après le nom des fichiers) : {serious}")

if "type_defaut_dominant" in table:
    types = table.loc[table["type_defaut_dominant"] != "", "type_defaut_dominant"].value_counts()
    if not types.empty:
        st.write("**Types de défaut dominants (pièces rejetées ou en contrôle humain)** : "
                 + ", ".join(f"{name} : {count}" for name, count in types.items())
                 + f" — détection `{lot.get('detector')}`.")
st.dataframe(table, hide_index=True, width="stretch")
st.download_button("Exporter les décisions (CSV)",
                   table.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                   f"tri_lot_{path.stem}.csv", "text/csv")

# ---------- localisation d'une pièce du lot ----------
st.subheader("Localisation d’une pièce du lot")
order = sorted(range(n), key=lambda i: (decisions[i] == ACCEPTED, -lot["p"][i]))  # rejets d'abord
choice = st.selectbox("Pièce", order, format_func=lambda i: f"{lot['files'][i]} · {decisions[i]} · "
                                                           f"P = {lot['p'][i]:.3f}")
if choice is not None:
    import hashlib
    import io

    from src.ui import show_detection, show_localization

    name = lot["files"][choice]
    stored = (lot.get("sources") or [None] * n)[choice]
    if stored:
        data = Path(stored).read_bytes()
    else:
        data = lot.get("data", {}).get(name)
    if data is None:
        st.caption("Image non disponible : relancez le tri.")
    else:
        def source() -> io.BytesIO:
            buffer = io.BytesIO(data)
            buffer.name = name
            return buffer

        try:
            show_localization(path, bundle, source(), hashlib.sha1(data).hexdigest(), "lot")
            show_detection(source(), "lot")
        except Exception as exc:
            st.error(f"Localisation indisponible : {exc}")
