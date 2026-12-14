"""PatchCore « léger » : détection d'anomalies apprise sur les pièces BONNES uniquement.

Principe (Roth et al., 2022, « Towards Total Recall in Industrial Anomaly Detection ») :
1. un réseau pré-entraîné sur ImageNet (WideResNet50-2, non réentraîné) décrit chaque petite zone
   (« patch ») de l'image par un vecteur, à partir de ses couches intermédiaires layer2 et layer3 ;
2. on met dans une « banque » les vecteurs des patchs de toutes les pièces BONNES du train, réduite par
   sous-échantillonnage glouton (coreset) pour garder des patchs variés et limiter la mémoire ;
3. pour une nouvelle pièce, chaque patch est comparé à son plus proche voisin dans la banque : plus il est
   loin de tout ce qui a été vu sur une bonne pièce, plus il est « anormal ». Le score de la pièce est le
   maximum sur ses patchs, et la carte des distances donne une carte d'anomalie pixel par pixel.
4. Le score brut est converti en P(défaut) par une régression logistique ajustée sur la VALIDATION
   (fonction croissante : l'ordre des pièces et l'AUC ne changent pas). Le seuil de tri est ensuite réglé
   sur la validation, exactement comme pour les autres modèles.

Prétraitement : la chaîne unique de src/services/imaging.py (PIL RGB -> redimensionnement bilinéaire 224)
puis la normalisation ImageNet de torchvision, partout (entraînement, évaluation, prédiction, tri).
Appareil : GPU si PyTorch CUDA est disponible ; variable d'environnement PATCHCORE_DEVICE=cpu pour forcer.
"""
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.config import IMAGE_SIZE, INTERPOLATION, SEED
from src.repositories.artifacts import ModelBundle, new_model_path, save_metadata
from src.repositories.workspace import load_prepared
from src.schemas import TrainingConfig
from src.services.decision import recall_threshold
from src.services.imaging import load_uint8, load_uint8_batch
from src.services.preprocessing import list_prepared
from src.services.training_seeds import seed_fields

PATCHCORE_ARCHITECTURE = "PatchCore"
BACKBONE = "wide_resnet50_2"
EMBED_DIM = 384  # réduction des 1 536 canaux (layer2 + layer3) par moyenne de canaux voisins
CORESET_RATIO = 0.10  # 10 % des patchs gardés dans la banque…
MAX_BANK = 16_384  # … dans la limite de 16 384 patchs
MAX_POOL = 400_000  # patchs candidats max avant coreset (sous-échantillonnage aléatoire au-delà)
PROJECTION_DIM = 128  # projection aléatoire utilisée seulement pour le calcul du coreset
MAP_SIGMA = 4  # lissage gaussien de la carte d'anomalie (pixels, image 224)
PATCHCORE_BOX_RATIO = 85  # cadres : zones > 85 % du maximum de la carte (et > niveau du seuil de tri)
BATCH_SIZE = 16
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
PREPROCESSING_DESCRIPTION = ("PIL RGB -> redimensionnement PIL bilinéaire 224x224 -> /255 -> normalisation "
                             "ImageNet (torchvision)")


def patchcore_device() -> str:
    import torch

    wanted = os.environ.get("PATCHCORE_DEVICE", "").lower()
    if wanted == "cpu" or not torch.cuda.is_available():
        return "cpu"
    # Même P(défaut) pour une image seule ou dans un lot : pas de TF32 ni d'algorithmes non déterministes.
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return "cuda"


def device_name(device: str) -> str:
    if device == "cpu":
        return "CPU"
    import torch

    return f"GPU ({torch.cuda.get_device_name(0)})"


class PatchCore:
    """Extracteur de patchs + banque de patchs de pièces bonnes + calibration du score."""

    def __init__(self, bank, device: str, calibration: dict | None = None):
        import torch
        from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
        from torchvision.models.feature_extraction import create_feature_extractor

        self.device = device
        network = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).eval()
        self.extractor = create_feature_extractor(network, {"layer2": "l2", "layer3": "l3"}).to(device).eval()
        self.bank = None if bank is None else torch.as_tensor(bank, dtype=torch.float32, device=device)
        self.calibration = calibration  # {"a": ..., "b": ...} : P = sigmoid(a × score + b)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    # ---------- caractéristiques ----------
    def embed(self, images_uint8: np.ndarray):
        """(N, 224, 224, 3) uint8 -> (N, 28, 28, EMBED_DIM) sur l'appareil de calcul.

        Les lots sont toujours complétés à BATCH_SIZE images (images noires retirées ensuite) : les calculs
        du GPU / processeur dépendent de la taille du lot, et une pièce doit avoir EXACTEMENT le même score
        seule (page Prédiction) ou dans un lot (évaluation, tri)."""
        import torch
        import torch.nn.functional as F

        count = len(images_uint8)
        if count > BATCH_SIZE:
            return torch.cat([self.embed(images_uint8[i:i + BATCH_SIZE]) for i in range(0, count, BATCH_SIZE)])
        if count < BATCH_SIZE:
            padding = np.zeros((BATCH_SIZE - count, *images_uint8.shape[1:]), dtype=np.uint8)
            images_uint8 = np.concatenate([images_uint8, padding])
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(self.device)
            x = (x.permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            features = self.extractor(x)
            # Agrégation locale 3×3 : chaque patch tient compte de son voisinage immédiat.
            l2 = F.avg_pool2d(features["l2"], 3, 1, 1)
            l3 = F.avg_pool2d(features["l3"], 3, 1, 1)
            l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
            joined = torch.cat([l2, l3], dim=1).permute(0, 2, 3, 1)  # N, 28, 28, 1536
            n, h, w, c = joined.shape
            reduced = F.adaptive_avg_pool1d(joined.reshape(-1, 1, c), EMBED_DIM)
            return reduced.reshape(n, h, w, EMBED_DIM)[:count]

    # ---------- score ----------
    def patch_scores(self, images_uint8: np.ndarray) -> np.ndarray:
        """Distance de chaque patch à son plus proche voisin dans la banque : (N, 28, 28)."""
        import torch

        embedding = self.embed(images_uint8)
        n, h, w, d = embedding.shape
        results = []
        with torch.inference_mode():
            # Image par image (784 patchs) et banque par blocs fixes : les calculs ont toujours la même forme,
            # donc le même résultat pour une pièce seule ou dans un lot.
            for patches in embedding.reshape(n, h * w, d):
                best = torch.full((h * w,), float("inf"), device=self.device)
                for start in range(0, self.bank.shape[0], 4096):
                    distances = torch.cdist(patches, self.bank[start:start + 4096])
                    best = torch.minimum(best, distances.min(dim=1).values)
                results.append(best)
        return torch.stack(results).reshape(n, h, w).cpu().numpy().astype(np.float64)

    def scores_and_maps(self, images_uint8: np.ndarray, with_maps: bool = True):
        """Score brut de chaque image (max des patchs) et carte d'anomalie 224×224 lissée."""
        from PIL import Image
        from scipy.ndimage import gaussian_filter

        scores, maps = [], []
        for start in range(0, len(images_uint8), BATCH_SIZE):
            patches = self.patch_scores(images_uint8[start:start + BATCH_SIZE])
            scores.extend(patches.reshape(len(patches), -1).max(axis=1))
            if with_maps:
                for grid in patches:
                    big = Image.fromarray(grid.astype(np.float32)).resize(
                        (IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.Resampling.BILINEAR)
                    maps.append(gaussian_filter(np.asarray(big, dtype=np.float32), MAP_SIGMA))
        return np.asarray(scores, dtype=float), (np.stack(maps) if with_maps and maps else None)

    def probability(self, scores: np.ndarray) -> np.ndarray:
        a, b = self.calibration["a"], self.calibration["b"]
        return 1 / (1 + np.exp(-(a * np.asarray(scores, dtype=float) + b)))

    def raw_score_for(self, p: float) -> float:
        """Score brut correspondant à une P(défaut) donnée (seuil des cadres sur la carte d'anomalie)."""
        p = min(max(p, 1e-6), 1 - 1e-6)
        return (math.log(p / (1 - p)) - self.calibration["b"]) / self.calibration["a"]


# ---------- coreset ----------
def greedy_coreset(features, size: int, seed: int):
    """Sous-échantillonnage glouton « k-center » : on ajoute à chaque fois le patch le plus éloigné de ceux
    déjà choisis. La banque couvre ainsi toute la variété des pièces bonnes avec peu de patchs."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.randn(features.shape[1], PROJECTION_DIM, generator=generator).to(features.device)
    reduced = features @ projection
    selected = [int(torch.randint(len(features), (1,), generator=generator))]
    min_distance = torch.cdist(reduced, reduced[selected[0]:selected[0] + 1]).squeeze(1)
    for _ in range(size - 1):
        index = int(torch.argmax(min_distance))
        selected.append(index)
        min_distance = torch.minimum(min_distance, torch.cdist(reduced, reduced[index:index + 1]).squeeze(1))
    return features[selected]


def calibrate(scores: np.ndarray, is_defect: np.ndarray) -> dict:
    """Régression logistique 1D sur la validation : score brut -> P(défaut), fonction croissante."""
    from sklearn.linear_model import LogisticRegression

    center, scale = float(np.mean(scores)), float(np.std(scores) or 1.0)
    model = LogisticRegression(C=100.0).fit(((scores - center) / scale)[:, None], is_defect.astype(int))
    slope = float(model.coef_[0, 0])
    if slope <= 0:
        raise ValueError("PatchCore ne sépare pas les pièces défectueuses des bonnes sur la validation.")
    return {"a": slope / scale, "b": float(model.intercept_[0]) - slope * center / scale}


# ---------- entraînement ----------
def train_patchcore(config: TrainingConfig, progress=None, status=None) -> Path:
    import torch
    import torchvision
    from sklearn.metrics import roc_auc_score

    status = status or (lambda _message: None)
    manifest = load_prepared()
    if manifest is None:
        raise ValueError("Aucun jeu de données préparé. Créez d’abord le split.")
    train_paths, train_labels, classes = list_prepared("train")
    val_paths, val_labels, _ = list_prepared("val")
    if len(classes) != 2 or config.defect_class not in classes:
        raise ValueError("Le contrôle qualité attend 2 classes, dont la classe défaut choisie.")
    defect_index = classes.index(config.defect_class)
    good_paths = [p for p, label in zip(train_paths, train_labels) if label != defect_index]
    if not good_paths:
        raise ValueError("Aucune pièce bonne dans le train.")

    torch.manual_seed(config.seed)
    device = patchcore_device()
    started = time.perf_counter()
    status(f"Chargement de WideResNet50-2 (poids ImageNet, ≈ 130 Mo au premier lancement) sur {device_name(device)}…")
    model = PatchCore(None, device)

    status(f"Extraction des patchs de {len(good_paths)} pièces BONNES…")
    fit_started = time.perf_counter()
    per_image = 28 * 28
    keep = min(per_image, max(1, MAX_POOL // len(good_paths)))
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    pool = []
    for start in range(0, len(good_paths), BATCH_SIZE):
        images = load_uint8_batch(good_paths[start:start + BATCH_SIZE])
        embedding = model.embed(images).reshape(len(images), per_image, EMBED_DIM)
        if keep < per_image:  # beaucoup d'images : sous-échantillonnage aléatoire des patchs
            index = torch.stack([torch.randperm(per_image, generator=generator)[:keep] for _ in images])
            embedding = torch.gather(embedding, 1, index.to(device)[..., None].expand(-1, -1, EMBED_DIM))
        pool.append(embedding.reshape(-1, EMBED_DIM))
        if progress:
            progress(0, 1, {})
    features = torch.cat(pool)
    bank_size = min(MAX_BANK, max(1, int(CORESET_RATIO * len(features))))
    status(f"Sélection de {bank_size} patchs représentatifs parmi {len(features)} (coreset)…")
    bank = greedy_coreset(features, bank_size, config.seed)
    del features, pool
    model.bank = bank
    training_seconds = time.perf_counter() - fit_started

    status("Calibration du score et calcul du seuil de tri sur la validation…")
    val_scores, _ = model.scores_and_maps(load_uint8_batch(val_paths), with_maps=False)
    is_defect_val = np.asarray(val_labels) == defect_index
    model.calibration = calibrate(val_scores, is_defect_val)
    p_val = model.probability(val_scores)
    threshold = recall_threshold(p_val, is_defect_val, config.target_recall)
    if progress:
        progress(1, 1, {})

    trained_at = datetime.now()
    model_path = new_model_path(f"patchcore_{trained_at:%Y%m%d_%H%M%S}", ".pt")
    torch.save({"bank": bank.to(torch.float16).cpu(), "calibration": model.calibration,
                "backbone": BACKBONE, "embed_dim": EMBED_DIM}, model_path)
    save_metadata(model_path, {
        "name": model_path.stem, "format": "patchcore", "architecture": PATCHCORE_ARCHITECTURE,
        "classes": classes, "defect_class": config.defect_class, "defect_index": defect_index,
        "crop": manifest.get("crop"), "image_size": list(IMAGE_SIZE), "interpolation": INTERPOLATION,
        "preprocessing": PREPROCESSING_DESCRIPTION,
        "dataset_id": manifest["dataset_id"], "test_fingerprint": manifest["test_fingerprint"],
        "val_fingerprint": manifest["val_fingerprint"], **seed_fields(config, manifest),
        "trained_at": trained_at.isoformat(timespec="seconds"),
        "train_images": len(good_paths), "train_per_class": {classes[1 - defect_index]: len(good_paths),
                                                              config.defect_class: 0},
        "trained_on": "pièces bonnes uniquement", "val_images": len(val_labels),
        "max_per_class": manifest.get("max_per_class"),
        "epochs_requested": 0, "epochs_run": 0, "fine_tune": False, "fine_tune_epochs": 0, "class_weight": None,
        "backbone": BACKBONE, "layers": ["layer2", "layer3"], "embed_dim": EMBED_DIM,
        "bank_size": int(bank_size), "patches_per_image_kept": int(keep), "coreset_ratio": CORESET_RATIO,
        "calibration": model.calibration, "map_sigma": MAP_SIGMA,
        "threshold": threshold, "raw_threshold": model.raw_score_for(threshold),
        "doubt_factor": config.doubt_factor, "target_recall": config.target_recall,
        "val_recall_at_threshold": float((p_val[is_defect_val] >= threshold).mean()),
        "val_auc": float(roc_auc_score(is_defect_val, val_scores)),
        "training_seconds": round(training_seconds, 1), "training_device": device_name(device),
        "total_seconds": round(time.perf_counter() - started, 1),
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__},
        "history": {},
    })
    return model_path


# ---------- chargement et prédiction ----------
def load_patchcore(path: Path) -> PatchCore:
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    return PatchCore(saved["bank"].float(), patchcore_device(), saved["calibration"])


def patchcore_p_defect(bundle: ModelBundle, images_uint8: np.ndarray) -> np.ndarray:
    scores, _ = bundle.model.scores_and_maps(images_uint8, with_maps=False)
    return bundle.model.probability(scores)


def anomaly_map(bundle: ModelBundle, source, crop=None) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(image 224×224 uint8, carte d'anomalie brute 224×224, score brut, P(défaut)) pour une image."""
    meta = bundle.metadata
    image = load_uint8(source, crop, tuple(meta["image_size"]), meta["interpolation"])
    scores, maps = bundle.model.scores_and_maps(image[None, ...])
    return image, maps[0], float(scores[0]), float(bundle.model.probability(scores)[0])


def map_overlay(image: np.ndarray, raw_map: np.ndarray, raw_threshold: float, alpha: float = 0.45) -> np.ndarray:
    """Carte d'anomalie superposée, échelle FIXE : 0 -> bleu, 2 × le score du seuil de tri -> rouge.
    Une pièce bonne reste donc bleue (pas de normalisation par le maximum de l'image)."""
    from src.services.gradcam import overlay

    return overlay(image, np.clip(raw_map / (2 * raw_threshold), 0, 1), alpha)
