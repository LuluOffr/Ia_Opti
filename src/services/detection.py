"""Détection des défauts avec cadres et type (YOLO11n, Ultralytics) — à partir d'annotations HUMAINES.

Dossiers (format YOLO, lu directement par Ultralytics) :
    data/yolo_det/
        data.yaml                      chemins + noms des classes (écrit par `write_data_yaml`)
        images/{train,val,test}/*.png
        labels/{train,val,test}/*.txt  une ligne par cadre : classe x_centre y_centre largeur hauteur (0-1)
Les cadres automatiques (candidats) sont dans data/yolo_det_candidats/ et ne servent JAMAIS de vérité :
seules les annotations corrigées et validées par l'équipe sont importées dans data/yolo_det/.

Les variables d'environnement YOLO_DET_DIR et DETECTION_MODELS_DIR permettent de pointer ailleurs
(utilisé pour l'essai avec des annotations factices, hors du projet).
"""
import io
import json
import os
import random
import shutil
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

from src.config import ARTIFACTS_DIR, DATA_DIR, IMAGE_EXTENSIONS, SEED

DETECTION_WEIGHTS = "yolo11n.pt"  # ≈ 5,4 Mo, téléchargé au premier entraînement dans artifacts/weights/
DET_IMAGE_SIZE = 320  # images 300×300 : on garde la résolution d'origine (pas de réduction à 224)


def det_dir() -> Path:
    return Path(os.environ.get("YOLO_DET_DIR", DATA_DIR / "yolo_det"))


def models_dir() -> Path:
    return Path(os.environ.get("DETECTION_MODELS_DIR", ARTIFACTS_DIR / "detection"))


# ---------- import des annotations validées ----------
def _class_names_from(root: Path) -> list[str] | None:
    """Noms des classes : data.yaml (Roboflow / Ultralytics) ou classes.txt (Label Studio)."""
    for yaml_path in root.rglob("data.yaml"):
        import yaml

        names = yaml.safe_load(yaml_path.read_text(encoding="utf-8")).get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names)]
        if names:
            return [str(n) for n in names]
    for txt in root.rglob("classes.txt"):
        names = [line.strip() for line in txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if names:
            return names
    return None


def _pairs(root: Path) -> list[tuple[Path, Path]]:
    """(image, fichier de cadres) pour toutes les images ayant un .txt de même nom dans un dossier labels/."""
    labels = {p.stem: p for p in root.rglob("*.txt") if p.parent.name == "labels" or "labels" in p.parts}
    images = [p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    return [(image, labels[image.stem]) for image in sorted(images) if image.stem in labels]


def import_annotations(source: Path | bytes, test_names: set[str] | None = None, val_ratio: float = 0.15) -> dict:
    """Importe un export YOLO (dossier ou ZIP Roboflow / Label Studio) dans data/yolo_det/.

    Les images dont le nom figure dans `test_names` (tirées du test officiel lors de la pré-annotation)
    vont dans test/ ; les autres sont réparties entre train/ et val/ (val_ratio, seed 42).
    Remplace le contenu précédent de data/yolo_det/ (les annotations source ne sont pas modifiées).
    """
    import tempfile

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        if isinstance(source, (bytes, bytearray)):
            with zipfile.ZipFile(io.BytesIO(source)) as archive:
                for item in archive.infolist():
                    target = (root / item.filename).resolve()
                    if root.resolve() not in target.parents and target != root.resolve():
                        raise ValueError("Chemin non autorisé dans l’archive.")
                archive.extractall(root)
        else:
            shutil.copytree(source, root / "source")
        names = _class_names_from(root)
        pairs = _pairs(root)
        if not names or not pairs:
            raise ValueError("Export non reconnu : il faut des images, des fichiers labels/*.txt (format YOLO) "
                             "et un data.yaml ou classes.txt avec les noms des classes.")
        if test_names is None:
            test_names = load_candidate_split().get("test", set())
        test = [p for p in pairs if _base_name(p[0].stem) in test_names]
        rest = [p for p in pairs if _base_name(p[0].stem) not in test_names]
        random.Random(SEED).shuffle(rest)
        n_val = max(1, round(len(rest) * val_ratio)) if len(rest) > 1 else 0
        splits = {"train": rest[n_val:], "val": rest[:n_val], "test": test}

        target = det_dir()
        for sub in ("images", "labels"):
            if (target / sub).exists():
                shutil.rmtree(target / sub)
        counts: dict[str, dict] = {}
        for split, items in splits.items():
            (target / "images" / split).mkdir(parents=True, exist_ok=True)
            (target / "labels" / split).mkdir(parents=True, exist_ok=True)
            boxes = {n: 0 for n in names}
            for image, label in items:
                shutil.copy2(image, target / "images" / split / image.name)
                shutil.copy2(label, target / "labels" / split / f"{image.stem}.txt")
                for line in label.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        boxes[names[int(line.split()[0])]] += 1
            counts[split] = {"images": len(items), "cadres": boxes}
    write_data_yaml(names)
    summary = {"imported_at": datetime.now().isoformat(timespec="seconds"), "classes": names, "splits": counts}
    (target / "import.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _base_name(stem: str) -> str:
    """Roboflow renomme « cast_def_0_12.png » en « cast_def_0_12_png.rf.<hash>.jpg » : on retrouve le nom."""
    return stem.split("_png.rf.")[0].split(".rf.")[0]


def load_candidate_split() -> dict[str, set[str]]:
    """Noms des images train / test choisis lors de la pré-annotation (data/yolo_det_candidats/split.json)."""
    path = candidates_dir() / "split.json"
    if not path.is_file():
        return {}
    content = json.loads(path.read_text(encoding="utf-8"))
    return {k: set(v) for k, v in content.items() if isinstance(v, list)}


def candidates_dir() -> Path:
    return Path(os.environ.get("YOLO_DET_CANDIDATES_DIR", DATA_DIR / "yolo_det_candidats"))


def write_data_yaml(names: list[str]) -> Path:
    root = det_dir()
    content = (f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
               "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    (root / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(content, encoding="utf-8")
    return root / "data.yaml"


def dataset_status() -> dict | None:
    path = det_dir() / "import.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------- entraînement et évaluation ----------
def train_detector(epochs: int = 50, status=None) -> dict:
    """Entraîne yolo11n (détection) sur data/yolo_det puis l'évalue sur les images de TEST annotées à la main."""
    from ultralytics import YOLO

    from src.config import YOLO_WEIGHTS_DIR
    from src.services.architectures import device_label, yolo_device

    status = status or (lambda _m: None)
    data_yaml = det_dir() / "data.yaml"
    info = dataset_status()
    if not data_yaml.is_file() or not info:
        raise ValueError("Aucune annotation importée dans data/yolo_det/.")
    if not info["splits"]["test"]["images"]:
        raise ValueError("Aucune image de test annotée : impossible de mesurer la détection.")
    YOLO_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    device = yolo_device()
    model = YOLO(str(YOLO_WEIGHTS_DIR / DETECTION_WEIGHTS))
    stamp = datetime.now()
    run_name = f"yolo11n-det_{stamp:%Y%m%d_%H%M%S}"
    status(f"Entraînement de la détection sur {device_label(device)} ({epochs} époques max)…")
    started = time.perf_counter()
    model.train(data=str(data_yaml), epochs=epochs, imgsz=DET_IMAGE_SIZE, batch=16, device=device, workers=0,
                seed=SEED, deterministic=True, patience=15, project=str(models_dir() / "runs"), name=run_name,
                exist_ok=True, plots=False, verbose=False, amp=False)
    seconds = time.perf_counter() - started
    best = Path(model.trainer.best)
    target = models_dir() / f"{run_name}.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    status("Évaluation sur les images de test annotées à la main…")
    metrics = evaluate_detector(target, device)
    summary = {"model": target.name, "trained_at": stamp.isoformat(timespec="seconds"),
               "training_seconds": round(seconds, 1), "device": device_label(device), "epochs": epochs,
               "classes": info["classes"], "dataset": info, "test": metrics,
               "annotations_factices": (det_dir() / "FACTICE.txt").is_file()}
    target.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def evaluate_detector(model_path: Path, device: str | None = None) -> dict:
    from ultralytics import YOLO

    from src.services.architectures import yolo_device

    model = YOLO(str(model_path))
    result = model.val(data=str(det_dir() / "data.yaml"), split="test", imgsz=DET_IMAGE_SIZE, batch=16,
                       device=device or yolo_device(), workers=0, plots=False, verbose=False,
                       project=str(models_dir() / "runs"), name="val", exist_ok=True)
    names = model.names
    per_class = {}
    for i, class_index in enumerate(result.box.ap_class_index):
        per_class[names[int(class_index)]] = {"rappel": float(result.box.r[i]), "précision": float(result.box.p[i]),
                                              "mAP50": float(result.box.ap50[i])}
    return {"mAP50": float(result.box.map50), "mAP50-95": float(result.box.map),
            "rappel": float(result.box.mr), "précision": float(result.box.mp), "par_classe": per_class}


# ---------- utilisation ----------
def latest_detector() -> Path | None:
    folder = models_dir()
    if not folder.is_dir():
        return None
    models = sorted((p for p in folder.glob("yolo11n-det_*.pt") if p.with_suffix(".json").is_file()),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    return models[0] if models else None


def detector_info(path: Path) -> dict:
    return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))


_loaded: dict[str, object] = {}


def detect(model_path: Path, sources: list, conf: float = 0.25) -> list[list[dict]]:
    """Cadres détectés pour chaque image : [{"label", "confidence", "x0", "y0", "x1", "y1"}] (pixels d'origine)."""
    from src.services.architectures import yolo_device
    from src.services.imaging import load_rgb

    key = f"{model_path}:{model_path.stat().st_mtime}"
    if key not in _loaded:
        from ultralytics import YOLO

        _loaded.clear()
        _loaded[key] = YOLO(str(model_path))
    model = _loaded[key]
    images = [load_rgb(s) for s in sources]
    output = []
    for start in range(0, len(images), 16):
        for result in model.predict(images[start:start + 16], imgsz=DET_IMAGE_SIZE, conf=conf, device=yolo_device(),
                                    verbose=False):
            boxes = []
            for xyxy, c, k in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist(), result.boxes.cls.tolist()):
                boxes.append({"label": model.names[int(k)], "confidence": float(c),
                              "x0": xyxy[0], "y0": xyxy[1], "x1": xyxy[2], "y1": xyxy[3]})
            output.append(sorted(boxes, key=lambda b: b["confidence"], reverse=True))
    return output


def dominant_type(boxes: list[dict]) -> str:
    """Type de défaut dominant d'une pièce : classe dont la somme des confiances est la plus grande."""
    if not boxes:
        return ""
    totals: dict[str, float] = {}
    for box in boxes:
        totals[box["label"]] = totals.get(box["label"], 0.0) + box["confidence"]
    return max(totals, key=totals.get)


# ---------- entraînement en arrière-plan (page Annotation assistée) ----------
_lock = threading.Lock()
_state = {"status": "idle", "message": "", "error": "", "result": None, "started": 0.0}


def detection_job() -> dict:
    with _lock:
        state = dict(_state)
    if state["status"] == "running":
        state["seconds"] = time.time() - state["started"]
    return state


def start_detection_training(epochs: int) -> None:
    with _lock:
        if _state["status"] == "running":
            raise ValueError("Un entraînement de détection est déjà en cours.")
        _state.update(status="running", message="Chargement d’Ultralytics…", error="", result=None, started=time.time())

    def status(message: str) -> None:
        with _lock:
            _state["message"] = message

    def run() -> None:
        try:
            result = train_detector(epochs, status)
            with _lock:
                _state.update(status="done", result=result, message="")
        except Exception as exc:  # affiché dans la page
            with _lock:
                _state.update(status="failed", error=str(exc), message="")

    threading.Thread(target=run, daemon=True).start()
