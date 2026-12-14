"""Entraînement via le thread d'arrière-plan (comme dans l'app), 1 époque, puis suppression du modèle produit.

    .\\.venv\\Scripts\\python.exe -m tests.test_jobs MobileNetV2 YOLO11n-cls
"""
import sys
import time

from src.repositories.workspace import load_prepared
from src.schemas import TrainingConfig, model_evaluation_path, model_metadata_path
from src.services import jobs
from src.services.decision import find_defect_class


def main(architectures: list[str]) -> int:
    defect = find_defect_class(list(load_prepared()["recap"]))
    failures = 0
    for arch in architectures:
        jobs.start_training(TrainingConfig(arch, 1, defect))
        while jobs.is_running():
            time.sleep(2)
        job = jobs.snapshot()
        ok = job.status == "done" and len(job.history) == 1
        failures += not ok
        print(f"{'OK   ' if ok else 'ÉCHEC'} {arch} : {job.status} {job.model_name} {job.history} {job.error}")
        if job.model_name:
            from src.config import ARTIFACTS_DIR

            path = ARTIFACTS_DIR / job.model_name
            for file in (path, model_metadata_path(path), model_evaluation_path(path)):
                file.unlink(missing_ok=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
