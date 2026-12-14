import os
import warnings
from pathlib import Path

# Avertissement Keras sans conséquence (nom de l'entrée du modèle) : masqué pour garder des journaux lisibles.
warnings.filterwarnings("ignore", message="The structure of `inputs` doesn't match the expected structure")

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# Ultralytics ne doit jamais installer de paquets tout seul.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_VERBOSE", "false")

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SOURCE_MANIFEST = DATA_DIR / "source.json"
PREPARED_DIR = DATA_DIR / "prepared"
PREPARED_MANIFEST = PREPARED_DIR / "manifest.json"
YOLO_WEIGHTS_DIR = ARTIFACTS_DIR / "weights"      # poids pré-entraînés téléchargés
YOLO_RUNS_DIR = ARTIFACTS_DIR / "yolo_runs"       # dossiers de travail d'Ultralytics

IMAGE_SIZE = (224, 224)
# Chaîne de prétraitement UNIQUE (src/services/imaging.py) :
# PIL RGB -> redimensionnement PIL bilinéaire 224x224 -> preprocess_input du modèle.
INTERPOLATION = "bilinear"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SEED = 42

# Recadrage : utile pour les anciennes images thermiques FLIR, désactivé par défaut.
DEFAULT_CROP = {"haut": 0.0, "bas": 0.0, "gauche": 0.0, "droite": 0.0}

# Dossiers ignorés lors de la recherche du dataset (version Kaggle 512x512 non découpée).
IGNORED_DIRECTORIES = {"casting_512x512"}
VALIDATION_RATIO = 0.15

# Tri : seuil le plus haut qui détecte au moins TARGET_RECALL des défauts (sur la validation).
# 99,5 % plutôt que 99 % : la validation (tirée du train Kaggle augmenté) est un peu optimiste.
TARGET_RECALL = 0.995
# Zone de doute en logit : contrôle humain si la cote de défaut p/(1-p) est entre
# cote(seuil) / DOUBT_FACTOR et cote(seuil) × DOUBT_FACTOR (voir src/services/decision.py).
DOUBT_FACTOR = 2.0

MAX_ZIP_ENTRY_BYTES = 100 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 10 * 1024 * 1024 * 1024

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
