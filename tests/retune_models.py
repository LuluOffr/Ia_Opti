"""Recalcule le seuil (validation) avec les réglages par défaut puis réévalue sur le test.

    .\\.venv\\Scripts\\python.exe -m tests.retune_models vgg16_20261124_102521.keras yolo11n-cls_20261124_102612.pt
"""
import sys

from src.config import ARTIFACTS_DIR, DOUBT_FACTOR, TARGET_RECALL
from src.repositories.artifacts import load_model_bundle, save_evaluation
from src.services.decision import doubt_bounds
from src.services.evaluation import comparison_row, evaluate_model, retune_threshold


def main(names: list[str]) -> int:
    for name in names:
        bundle = load_model_bundle(ARTIFACTS_DIR / name)
        old = bundle.metadata["threshold"]
        meta = retune_threshold(bundle, TARGET_RECALL, DOUBT_FACTOR)
        low, high = doubt_bounds(meta["threshold"], DOUBT_FACTOR)
        print(f"{name} : seuil {old:.3f} -> {meta['threshold']:.3f} (rappel val {meta['val_recall_at_threshold']:.4f}),"
              f" zone de doute [{low:.3f} ; {high:.3f}]")
        save_evaluation(bundle.path, evaluate_model(bundle))
        print(f"  {comparison_row(bundle.path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
