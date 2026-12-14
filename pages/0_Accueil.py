import streamlit as st

from src.theme import cards, section

st.html("""
<div class="qc-hero">
  <div class="qc-eyebrow">Inspection visuelle · Fonderie</div>
  <h1 class="qc-title">Chaque pièce, inspectée<br><span class="qc-gradient">en un clin d’œil.</span></h1>
  <div class="qc-sub">Déposez la photo d’une pièce ou d’un lot complet. L’IA décide <b>ACCEPTÉ</b>,
  <b>REJET</b> ou <b>CONTRÔLE HUMAIN</b>, montre où se trouve le défaut et compare plusieurs modèles
  (VGG16, ResNet50, MobileNetV2, YOLO11n-cls, PatchCore).</div>
</div>
""")

try:  # Liens actifs seulement quand la page est ouverte via app.py (menu st.navigation).
    c1, c2, _ = st.columns([1, 1, 2])
    c1.page_link("pages/5_Prediction.py", label="Contrôler une pièce", icon=":material/center_focus_strong:")
    c2.page_link("pages/6_Tri_lot.py", label="Trier un lot", icon=":material/view_module:")
except Exception:
    pass

cards([
    ("🎯", "Décision en trois issues",
     "Une probabilité de défaut <b>P</b>, un seuil réglé pour détecter au moins <b>99,5 %</b> des pièces "
     "défectueuses, et une zone de doute envoyée à un opérateur."),
    ("🔍", "Défaut localisé",
     "Grad-CAM ou carte d’anomalie PatchCore, avec des cadres autour des zones suspectes."),
    ("⚡", "Lot entier en secondes",
     "Quelques millisecondes par pièce, export CSV des décisions, statistiques de rebut."),
])

section("Principe du tri", "pourquoi on préfère rejeter une bonne pièce")
cards([
    ("📈", "Probabilité", "Le modèle donne pour chaque pièce P(défaut), entre 0 et 1."),
    ("🎚️", "Seuil", "Au-dessus du seuil de tri, la pièce est rejetée ; en dessous, acceptée."),
    ("🤝", "Zone de doute", "Autour du seuil, les cas incertains partent en contrôle humain."),
    ("🛡️", "Coût asymétrique",
     "Un défaut accepté part chez le client ; une bonne pièce rejetée ne coûte qu’un recontrôle."),
], numbered=True)

section("Atelier IA", "pour entraîner vos propres modèles")
cards([
    ("🗂️", "Données", "Archive ZIP ou dossier, un sous-dossier par classe."),
    ("✂️", "Préparation", "Découpage train / validation / test."),
    ("🧠", "Entraînement", "Keras, YOLO ou PatchCore, sur CPU ou GPU."),
    ("📊", "Évaluation", "Matrices de confusion et comparaison des modèles."),
], numbered=True)

with st.expander("Format de données attendu"):
    st.markdown("""
Dataset Kaggle *Casting product image data for quality inspection* (vues de dessus de roues de pompe en
fonte), ou toute archive ZIP / dossier contenant un dossier par classe, éventuellement déjà découpé :
```text
casting_data/
├── train/ def_front/ cast_def_0_0.jpeg …   ok_front/ cast_ok_0_1.jpeg …
└── test/  def_front/ …                      ok_front/ …
```
Les images sont enregistrées dans `data/` et les modèles dans `artifacts/`.
""")
