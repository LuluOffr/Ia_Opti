"""Planche d'exemples des types de défauts PROPOSÉS -> rapport/annotation/exemples_types_defauts.png.

    .\\.venv\\Scripts\\python.exe -m tests.make_class_examples

Images choisies à la main dans le test officiel (def_front) après examen visuel. Liste à valider par Émile.
"""
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import PREPARED_DIR, ROOT_DIR  # noqa: E402

EXAMPLES = {
    "trou (soufflure, piqûre)\npetit trou sombre et rond DANS la surface": [
        "cast_def_0_1499", "cast_def_0_9747", "new__0_7229", "new__0_7323"],
    "manque_matiere (encoche, ébréchure)\nmatière absente SUR UN BORD": [
        "cast_def_0_663", "cast_def_0_1424", "cast_def_0_7442", "new__0_5223"],
    "bavure (excès de matière)\nbord extérieur irrégulier, matière en trop": [
        "cast_def_0_3388", "cast_def_0_1211", "cast_def_0_2516", "cast_def_0_1172"],
    "fissure (ou rayure)\ntrait fin, souvent radial": [
        "cast_def_0_5251", "cast_def_0_2341", "cast_def_0_2244"],
}


def main() -> int:
    out = ROOT_DIR / "rapport" / "annotation"
    out.mkdir(parents=True, exist_ok=True)
    columns = max(len(names) for names in EXAMPLES.values())
    figure = Figure(figsize=(3 + 2.6 * columns, 2.8 * len(EXAMPLES)))
    grid = figure.add_gridspec(len(EXAMPLES), columns + 1, width_ratios=[1.3] + [1] * columns,
                               left=0.01, right=0.99, top=0.93, bottom=0.04, wspace=0.05, hspace=0.25)
    for row, (title, names) in enumerate(EXAMPLES.items()):
        label = figure.add_subplot(grid[row, 0])
        label.axis("off")
        label.text(1, 0.5, title, ha="right", va="center", fontsize=10)
        for col, name in enumerate(names):
            axis = figure.add_subplot(grid[row, col + 1])
            axis.imshow(Image.open(PREPARED_DIR / "test" / "def_front" / f"{name}.png").convert("RGB"))
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_xlabel(name, fontsize=8, labelpad=2)
    figure.suptitle("Types de défauts PROPOSÉS pour l'annotation (à valider) — exemples du test officiel",
                    fontsize=13)
    figure.text(0.5, 0.01, "Une pièce peut avoir plusieurs défauts : un cadre par défaut. Trou qui touche le bord "
                           "→ manque_matiere. En cas de doute : « autre ».", ha="center", fontsize=9)
    path = out / "exemples_types_defauts.png"
    figure.savefig(path, dpi=100)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
