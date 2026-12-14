import streamlit as st

st.set_page_config(page_title="Contrôle qualité fonderie", page_icon="⚙️", layout="wide")
st.title("Contrôle qualité de pièces de fonderie par IA")
st.markdown("En sortie de production, l’application analyse la photo d’une pièce (ou d’un lot) et décide : "
            "**ACCEPTÉ**, **REJET** ou **CONTRÔLE HUMAIN**. Elle montre où se trouve le défaut et compare "
            "plusieurs modèles d’IA.")

st.markdown("""
### Principe du tri
1. Le modèle donne pour chaque pièce une probabilité de défaut **P(défaut)**, entre 0 et 1.
2. Si P(défaut) dépasse le **seuil de tri**, la pièce est rejetée ; sinon elle est acceptée.
3. Le seuil est réglé pour détecter **au moins 99,5 % des pièces défectueuses** (sur la validation).
4. Autour du seuil, une **zone de doute** (cote de défaut entre la moitié et le double de celle du seuil)
   envoie les cas incertains en **contrôle humain**.
5. Une pièce défectueuse acceptée part chez le client (retour, panne, image de marque) ; une bonne pièce
   rejetée ne coûte qu’un recontrôle ou une pièce. On préfère donc rejeter quelques bonnes pièces plutôt que
   laisser passer un défaut.
""")

st.info("Suivez les étapes du menu latéral : données → préparation → entraînement → évaluation → "
        "prédiction → tri d’un lot.")
st.markdown("""
### Format attendu
Dataset Kaggle *Casting product image data for quality inspection* (vues de dessus de roues de pompe en
fonte), ou toute archive ZIP / dossier contenant un dossier par classe, éventuellement déjà découpé :
```text
casting_data/
├── train/ def_front/ cast_def_0_0.jpeg …   ok_front/ cast_ok_0_1.jpeg …
└── test/  def_front/ …                      ok_front/ …
```
Les images sont enregistrées dans `data/` et les modèles dans `artifacts/`.
""")
