"""Ouvre chaque page Streamlit (sans navigateur) et vérifie qu'aucune exception ni erreur n'apparaît.

    .\\.venv\\Scripts\\python.exe -m tests.test_pages
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["app.py", "pages/0_Accueil.py", "pages/1_Donnees.py", "pages/2_Preparation.py", "pages/3_Entrainement.py",
         "pages/4_Evaluation.py", "pages/5_Prediction.py", "pages/6_Tri_lot.py", "pages/7_Annotation.py"]


def theme_test() -> int:
    """Le nettoyeur HTML de Streamlit (DOMPurify) supprime une balise <style> ou <script> entière si son texte
    contient « < » suivi d'une lettre, de « / » ou de « ! » : le thème ou l'intro disparaîtraient sans erreur."""
    import re

    from src import theme

    blocks = {"src/theme.css": theme.CSS_FILE.read_text(encoding="utf-8"),
              "script de l'intro": theme._INTRO_SCRIPT.split("<script>", 1)[1].rsplit("</script>", 1)[0],
              "script de réfraction": theme._REFRACTION.split("<script>", 1)[1].rsplit("</script>", 1)[0]}
    failures = 0
    for name, text in blocks.items():
        bad = re.findall(r".{0,20}<[/\w!].{0,20}", text)
        failures += bool(bad)
        print(f"{'ÉCHEC' if bad else 'OK   '} {name} sans motif « <balise » {bad or ''}")
    return failures


def main() -> int:
    failures = theme_test()
    for page in PAGES:
        app = AppTest.from_file(str(ROOT / page), default_timeout=180).run()
        problems = [str(e.value) for e in app.exception] + [str(e.value) for e in app.error]
        failures += bool(problems)
        print(f"{'ÉCHEC' if problems else 'OK   '} {page} {problems or ''}")
    failures += sort_folder_test()
    return 1 if failures else 0


def sort_folder_test() -> int:
    """Page Tri d'un lot : tri du dossier test/def_front préparé, pour chaque type de modèle
    (Keras, YOLO, PatchCore), puis affichage de la localisation de la première pièce."""
    from src.config import PREPARED_DIR
    from src.repositories.artifacts import list_models, load_metadata

    folder = PREPARED_DIR / "test" / "def_front"
    if not folder.is_dir():
        print("—     tri de lot : pas de dossier test/def_front, test ignoré")
        return 0
    failures = 0
    for model in {(load_metadata(p) or {}).get("format"): p for p in list_models()}.values():
        app = AppTest.from_file(str(ROOT / "pages/6_Tri_lot.py"), default_timeout=600).run()
        app.checkbox(key="widget_toutes_versions").check().run()  # versions masquées par la vue simple
        app.selectbox(key="widget_modele_tous").select(str(model)).run()
        app.text_input[0].input(str(folder)).run()
        next(b for b in app.button if b.label == "Trier le dossier").click().run()
        # L'alerte rouge « Pièces défectueuses acceptées » est un résultat attendu, pas un bug.
        problems = [str(e.value) for e in app.exception] + [
            str(e.value) for e in app.error if not str(e.value).startswith("Pièces défectueuses acceptées")]
        metrics = {m.label: m.value for m in app.metric}
        ok = not problems and metrics.get("Pièces") == str(len(list(folder.iterdir())))
        failures += not ok
        print(f"{'OK   ' if ok else 'ÉCHEC'} tri de lot {model.name} : {metrics} {problems or ''}")
    return failures


if __name__ == "__main__":
    sys.exit(main())
