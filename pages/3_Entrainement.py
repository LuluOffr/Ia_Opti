import pandas as pd
import streamlit as st

from src.config import DOUBT_FACTOR, SEED, TARGET_RECALL
from src.repositories.artifacts import list_models, load_metadata
from src.repositories.workspace import load_prepared, same_split
from src.schemas import TrainingConfig
from src.services import jobs
from src.services.architectures import ALL_ARCHITECTURES, PATCHCORE_ARCHITECTURE, YOLO_ARCHITECTURE
from src.services.decision import doubt_factor, find_defect_class
from src.theme import page_header

page_header("Atelier IA · Étape 3", "Entraînement",
            "Choisissez une architecture et lancez l’apprentissage ; la progression s’affiche en direct.")
manifest = load_prepared()
if manifest is None:
    st.info("Créez d’abord le split dans la page Préparation.")
    st.stop()

ARCH_HELP = {
    "VGG16": "Réseau classique, simple et robuste ; lent sur processeur (≈ 60 Mo).",
    "ResNet50": "Réseau plus profond à connexions résiduelles (≈ 100 Mo).",
    "MobileNetV2": "Réseau léger conçu pour le mobile : rapide sur processeur (≈ 10 Mo).",
    YOLO_ARCHITECTURE: "YOLO11 nano en mode classification (Ultralytics / PyTorch) : très léger (≈ 3 Mo).",
    PATCHCORE_ARCHITECTURE: "Détection d’anomalies : apprend seulement à quoi ressemble une pièce BONNE (aucune "
                            "image de défaut à l’entraînement), puis signale tout ce qui s’en écarte et produit "
                            "une carte d’anomalie. Réseau WideResNet50 pré-entraîné, non réentraîné (≈ 130 Mo "
                            "téléchargés au premier lancement) ; GPU si disponible.",
}


def minutes(seconds: float) -> str:
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def show_curves(history: list[dict]) -> None:
    if not history:
        return
    frame = pd.DataFrame(history).set_index("epoch")
    names = {"accuracy": "entraînement", "val_accuracy": "validation", "loss": "entraînement",
             "val_loss": "validation"}
    accuracy, loss = st.columns(2)
    for column, keys, title in ((accuracy, ["accuracy", "val_accuracy"], "Précision (accuracy)"),
                                (loss, ["loss", "val_loss"], "Perte")):
        present = [k for k in keys if k in frame]
        if present:
            column.caption(title)
            column.line_chart(frame[present].rename(columns=names))


@st.fragment(run_every=2)
def live_progress() -> None:
    job = jobs.snapshot()
    if job.status != "running":
        st.rerun()
    st.progress(min(len(job.history) / max(job.epochs, 1), 1.0), text=f"{job.message} · {minutes(job.seconds)}")
    show_curves(job.history)


classes = sorted(manifest["recap"])
architecture = st.selectbox("Architecture", ALL_ARCHITECTURES, help="\n\n".join(f"**{k}** : {v}"
                                                                                for k, v in ARCH_HELP.items()))
st.caption(ARCH_HELP[architecture])
guess = find_defect_class(classes)
defect_class = st.selectbox("Classe « défaut »", classes, index=classes.index(guess) if guess else 0,
                            help="P(défaut) = probabilité de cette classe. Enregistrée avec le modèle.")
is_patchcore = architecture == PATCHCORE_ARCHITECTURE
epochs = st.slider("Nombre maximal d’époques", 1, 50, 10, disabled=is_patchcore,
                   help="Une époque = le modèle voit toutes les images d’entraînement une fois. "
                        "L’arrêt anticipé stoppe si la validation ne progresse plus (4 époques) "
                        "et garde la meilleure époque. Sans objet pour PatchCore (une seule passe).")
is_yolo = architecture == YOLO_ARCHITECTURE or is_patchcore  # pas de fine-tuning Keras
fine_tune = st.checkbox("Fine-tuning du dernier bloc (lent sur processeur)", value=False, disabled=is_yolo,
                        help="Après la phase 1, dégèle le dernier bloc du réseau pré-entraîné "
                             "et continue avec un learning rate de 1e-5.")
fine_tune_epochs = st.slider("Époques de fine-tuning", 1, 20, 5) if fine_tune and not is_yolo else 0

seed = st.number_input("Seed d’entraînement", min_value=0, value=SEED, step=1,
                       help="Fixe le hasard de l’entraînement : initialisation, augmentation, ordre des lots. "
                            "Changer la seed et comparer montre si un écart entre modèles est réel ou dû au "
                            "hasard. La validation et le test ne changent pas.")

with st.expander("Réglage du tri"):
    target_recall = st.slider("Part minimale de défauts détectés (rappel visé)", 0.90, 1.00, TARGET_RECALL, 0.005,
                              format="%.3f", help="Le seuil est le plus haut qui détecte au moins cette part "
                                                  "des pièces défectueuses de la validation.")
    factor = st.slider("Facteur de doute (contrôle humain)", 1.0, 5.0, DOUBT_FACTOR, 0.1,
                       help="Contrôle humain si la cote de défaut P/(1−P) est entre cote(seuil) ÷ facteur et "
                            "cote(seuil) × facteur. Avec 2 : seuil 0,08 → zone [0,04 ; 0,15] ; "
                            "seuil 0,84 → zone [0,72 ; 0,91]. 1 = pas de zone de doute.")

if st.button("Lancer l’entraînement", type="primary", disabled=jobs.is_running()):
    try:
        jobs.start_training(TrainingConfig(architecture, epochs, defect_class, fine_tune and not is_yolo,
                                           fine_tune_epochs, target_recall, factor, int(seed)))
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))

current = jobs.snapshot()
if current.status == "running":
    st.info(f"Entraînement {current.architecture} en cours. Vous pouvez changer de page sans l’interrompre.")
    live_progress()
elif current.status == "failed":
    st.error(f"Échec de l’entraînement après {minutes(current.seconds)} : {current.error}")
elif current.status == "done":
    st.success(f"Entraînement terminé en {minutes(current.seconds)}. Modèle enregistré : {current.model_name}")
    show_curves(current.history)

st.subheader("Modèles enregistrés")
rows = []
for path in list_models():
    meta = load_metadata(path) or {}
    rows.append({"Modèle": path.name, "Architecture": meta.get("architecture"),
                 "Images train": meta.get("train_images"), "Époques": meta.get("epochs_run"),
                 "Fine-tuning": "oui" if meta.get("fine_tune") else "non",
                 "Durée": minutes(meta.get("training_seconds", 0)),
                 "Seuil": round(meta.get("threshold", float("nan")), 3), "Facteur de doute": doubt_factor(meta),
                 "Seed": meta.get("train_seed", meta.get("seed")),
                 "Préparation actuelle": "oui" if meta.get("dataset_id") == manifest["dataset_id"] else "non",
                 "Même test (comparable)": "oui" if same_split(meta, manifest, "test") else "non"})
if rows:
    st.dataframe(rows, hide_index=True)
else:
    st.caption("Aucun modèle pour l’instant.")
