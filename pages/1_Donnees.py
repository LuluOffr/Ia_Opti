from pathlib import Path

import streamlit as st

from src.repositories.workspace import load_source, save_source
from src.services import jobs
from src.services.datasets import extract_dataset_zip, find_dataset_root, inspect_dataset
from src.theme import page_header

page_header("Atelier IA · Étape 1", "Données",
            "Importez une archive ZIP ou indiquez un dossier : un sous-dossier par classe.")
st.write("Importez un ZIP ou indiquez un dossier local contenant les photos de pièces, avec un sous-dossier "
         "par classe (par ex. `def_front` et `ok_front`). Si le dataset contient déjà `train/` et `test/` "
         "(cas Kaggle), ce découpage est conservé. Le dossier `casting_512x512` est ignoré.")

busy = jobs.is_running()
if busy:
    st.warning("Un entraînement est en cours : le changement de données est désactivé.")


def register(root: Path) -> None:
    save_source(inspect_dataset(root))


zip_tab, folder_tab = st.tabs(["Archive ZIP", "Dossier local"])
with zip_tab:
    uploaded = st.file_uploader("Archive du dataset", type=["zip"])
    if uploaded and st.button("Importer et analyser", type="primary", disabled=busy):
        try:
            with st.spinner("Extraction et vérification des images…"):
                register(extract_dataset_zip(uploaded.getvalue()))
        except Exception as exc:
            st.error(str(exc))
with folder_tab:
    folder = st.text_input("Chemin du dossier", placeholder=r"C:\Users\moi\Documents\casting_data")
    st.caption("Le dataset téléchargé par kagglehub se trouve dans `data\\kaggle\\datasets\\…`.")
    if folder and st.button("Analyser le dossier", type="primary", disabled=busy):
        try:
            path = Path(folder.strip().strip('"'))
            if not path.is_dir():
                raise ValueError("Ce dossier n’existe pas.")
            root = find_dataset_root(path)
            if root is None:
                raise ValueError("Aucun dossier de classes trouvé dans ce dossier.")
            with st.spinner("Vérification des images…"):
                register(root)
        except Exception as exc:
            st.error(str(exc))

summary = load_source()
if summary:
    st.success(f"Dataset actif : {summary['total']} images dans {len(summary['classes'])} classes.")
    st.caption(summary["root"])
    if summary.get("layout") == "split":
        st.info("Découpage train / test fourni : le test officiel sera conservé complet.")
        splits = summary["splits"]
        st.dataframe([{"Classe": c, "Train": splits["train"][c], "Test": splits["test"].get(c, 0),
                       "Total": n} for c, n in summary["classes"].items()], hide_index=True)
    else:
        st.dataframe([{"Classe": name, "Images valides": count} for name, count in summary["classes"].items()],
                     hide_index=True)
    if summary["invalid"]:
        st.warning(f"{len(summary['invalid'])} image(s) illisible(s) seront ignorées lors de la préparation.")
        with st.expander("Voir les fichiers illisibles"):
            st.write(summary["invalid"])
