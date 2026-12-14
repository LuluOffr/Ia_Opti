"""Point d'entrée : `streamlit run app.py`. Menu avec des noms de pages accentués (st.navigation)."""
import streamlit as st

st.set_page_config(page_title="Contrôle qualité fonderie", page_icon="⚙️", layout="wide")
# Barre latérale plus large : le nom complet du modèle (ex. yolo11n-cls_20261124_105740.pt) reste lisible.
st.markdown("<style>section[data-testid='stSidebar']{width:380px !important; min-width:380px !important}</style>",
            unsafe_allow_html=True)

PAGES = [  # (fichier, titre affiché, adresse dans le navigateur)
    ("pages/0_Accueil.py", "Accueil", "accueil"),
    ("pages/1_Donnees.py", "Données", "Donnees"),
    ("pages/2_Preparation.py", "Préparation", "Preparation"),
    ("pages/3_Entrainement.py", "Entraînement", "Entrainement"),
    ("pages/4_Evaluation.py", "Évaluation", "Evaluation"),
    ("pages/5_Prediction.py", "Prédiction", "Prediction"),
    ("pages/6_Tri_lot.py", "Tri d’un lot", "Tri_lot"),
    ("pages/7_Annotation.py", "Annotation assistée", "Annotation"),
]
st.navigation([st.Page(path, title=title, url_path=url, default=(i == 0))
               for i, (path, title, url) in enumerate(PAGES)]).run()
