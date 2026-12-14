"""Point d'entrée : `streamlit run app.py`. Menu par sections, avec des noms de pages accentués (st.navigation)."""
import streamlit as st

from src.theme import apply_theme, brand, intro_overlay, replay_intro_button

st.set_page_config(page_title="Fonderie Vision · Contrôle qualité", page_icon="src/favicon.png", layout="wide")
apply_theme()
brand()
intro_overlay()          # premier affichage de la session seulement
replay_intro_button()    # « Revoir l'intro », en bas de la barre latérale

SECTIONS = {  # section du menu : [(fichier, titre affiché, adresse dans le navigateur, icône)]
    "": [("pages/0_Accueil.py", "Accueil", "accueil", ":material/home:")],
    "Contrôle": [
        ("pages/5_Prediction.py", "Contrôle d’une pièce", "Prediction", ":material/center_focus_strong:"),
        ("pages/6_Tri_lot.py", "Tri d’un lot", "Tri_lot", ":material/view_module:"),
    ],
    "Atelier IA": [
        ("pages/1_Donnees.py", "Données", "Donnees", ":material/database:"),
        ("pages/2_Preparation.py", "Préparation", "Preparation", ":material/tune:"),
        ("pages/3_Entrainement.py", "Entraînement", "Entrainement", ":material/model_training:"),
        ("pages/4_Evaluation.py", "Évaluation", "Evaluation", ":material/insights:"),
        ("pages/7_Annotation.py", "Annotation assistée", "Annotation", ":material/draw:"),
    ],
}
st.navigation({section: [st.Page(path, title=title, url_path=url, icon=icon, default=(url == "accueil"))
                         for path, title, url, icon in pages]
               for section, pages in SECTIONS.items()}).run()
