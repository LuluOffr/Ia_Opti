"""Entraînement en arrière-plan.

Streamlit interrompt le script d'une page à chaque interaction ou changement de
page : l'entraînement tourne donc dans un thread, sans aucun appel à Streamlit,
et les pages ne font que lire son état. Un seul entraînement à la fois.
"""
import copy
import logging
import threading
import time
from dataclasses import dataclass, field

from src.schemas import TrainingConfig

logger = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    status: str = "idle"  # idle | running | done | failed
    architecture: str = ""
    epochs: int = 0
    message: str = ""
    history: list[dict] = field(default_factory=list)
    model_name: str = ""
    error: str = ""
    started_at: float = 0.0
    seconds: float = 0.0


_lock = threading.Lock()
_job = TrainingJob()


def snapshot() -> TrainingJob:
    with _lock:
        job = copy.deepcopy(_job)
    if job.status == "running":
        job.seconds = time.time() - job.started_at
    return job


def is_running() -> bool:
    with _lock:
        return _job.status == "running"


def start_training(config: TrainingConfig) -> None:
    global _job
    with _lock:
        if _job.status == "running":
            raise ValueError("Un entraînement est déjà en cours.")
        total = config.epochs + (config.fine_tune_epochs if config.fine_tune else 0)
        _job = TrainingJob(status="running", architecture=config.architecture, epochs=total,
                           message="Chargement des bibliothèques d’IA…", started_at=time.time())
    threading.Thread(target=_run, args=(config,), daemon=True).start()


def _on_epoch(epoch: int, total: int, logs: dict) -> None:
    with _lock:
        _job.history.append({"epoch": epoch, **{k: float(v) for k, v in logs.items()}})
        _job.epochs = total
        _job.message = f"Époque {epoch}/{total}"


def _on_status(message: str) -> None:
    with _lock:
        _job.message = message


def run_training(config: TrainingConfig, progress=None, status=None):
    """Lance l'entraînement adapté (Keras ou YOLO) ; utilisable aussi hors Streamlit (tests)."""
    from src.services.architectures import PATCHCORE_ARCHITECTURE, YOLO_ARCHITECTURE

    if config.architecture == PATCHCORE_ARCHITECTURE:
        from src.services.patchcore import train_patchcore  # import tardif de PyTorch

        return train_patchcore(config, progress, status)
    if config.architecture == YOLO_ARCHITECTURE:
        from src.services.yolo_training import train_yolo_model  # import tardif de PyTorch

        return train_yolo_model(config, progress, status)
    from src.services.training import train_keras_model  # import tardif de TensorFlow

    return train_keras_model(config, progress, status)


def _run(config: TrainingConfig) -> None:
    try:
        model_path = run_training(config, _on_epoch, _on_status)
    except Exception as exc:
        logger.exception("Échec de l'entraînement")
        with _lock:
            _job.status, _job.error, _job.message = "failed", str(exc), ""
            _job.seconds = time.time() - _job.started_at
        return
    with _lock:
        _job.status, _job.model_name, _job.message = "done", model_path.name, ""
        _job.seconds = time.time() - _job.started_at
