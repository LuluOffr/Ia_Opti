"""Captures d'écran de l'app (une par page, avec des résultats affichés) -> rapport/captures/.

    .\\.venv\\Scripts\\python.exe -m tests.capture_pages [--model ResNet50] [--extra-models PatchCore]

Nécessite Playwright + Chromium (python -m pip install playwright ; python -m playwright install chromium).
Le script démarre Streamlit sur un port libre, ouvre chaque page dans Chromium sans fenêtre, effectue les
actions utiles (choix du modèle, envoi d'une pièce défectueuse et d'une bonne, tri d'un petit lot) puis
enregistre les captures. Les pages sont ouvertes avec `?intro=0` (sans l'intro vidéo) ; 4 images de l'intro
(début, impact, icône, passage vers l'app) et l'Accueil en 1920×1080 sont capturés à part.
À relancer après chaque évolution de l'app.
"""
import argparse
import socket
import subprocess
import sys
import time
import urllib.request

from src.config import PREPARED_DIR, ROOT_DIR

OUT_DIR = ROOT_DIR / "rapport" / "captures"
DEFECT_IMAGE = PREPARED_DIR / "test" / "def_front" / "cast_def_0_1059.png"
GOOD_IMAGE = PREPARED_DIR / "test" / "ok_front" / "cast_ok_0_10.png"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_streamlit(port: int) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", str(port),
         "--browser.gatherUsageStats", "false", "--theme.base", "light"],
        cwd=ROOT_DIR, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1)
            return process
        except OSError:
            time.sleep(0.5)
    process.kill()
    raise RuntimeError("Streamlit n'a pas démarré.")


def wait_idle(page, extra: float = 1.5, timeout: float = 600) -> None:
    """Attend la fin des calculs : plus d'indicateur « Running » ni de spinner."""
    page.wait_for_load_state("networkidle")
    deadline = time.time() + timeout
    time.sleep(1.0)
    while time.time() < deadline:
        busy = page.locator('[data-testid="stStatusWidget"]').count() + page.locator('[data-testid="stSpinner"]').count()
        if busy == 0:
            break
        time.sleep(0.5)
    time.sleep(extra)


def select_model(page, model: str | None) -> None:
    """Tape le début du nom lisible (« ResNet50 », « PatchCore ») dans la liste simple de la barre latérale."""
    if not model:
        return
    box = page.locator('[data-testid="stSidebar"] [data-testid="stSelectbox"]').first
    box.click()
    page.keyboard.type(model)
    page.keyboard.press("Enter")
    wait_idle(page)


def shot(page, name: str, height: int | None = None) -> None:
    if height:
        page.set_viewport_size({"width": 1440, "height": height})
        wait_idle(page, 0.8)
    path = OUT_DIR / f"{name}.png"
    page.screenshot(path=str(path), full_page=True)
    print(f"  {path.relative_to(ROOT_DIR)}")


# Instants de la vidéo d'intro capturés (secondes), choisis sur la vidéo de Kevin Downey Junior (static/intro.mp4).
INTRO_FRAMES = (("intro_1_debut", 0.6), ("intro_2_impact", 1.95), ("intro_3_icone", 4.6), ("intro_4_passage", 5.8))


def capture_intro(browser, base: str) -> None:
    """4 images de l'intro telle que l'app la joue (1920×1080), puis l'Accueil en 1920×1080 (pour l'auteur
    de l'intro, qui doit finir la vidéo sur ce fond). La vidéo est mise en pause à chaque instant voulu."""
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    page.goto(f"{base}/")
    page.wait_for_function("() => { const v = document.querySelector('.qc-intro video'); return v && v.readyState >= 2; }",
                           timeout=30000)
    page.evaluate("() => { const el = document.querySelector('.qc-intro'); el.style.animation = 'none'; "
                  "el.querySelector('video').pause(); }")
    for name, second in INTRO_FRAMES:
        page.evaluate("""(t) => new Promise(done => { const v = document.querySelector('.qc-intro video');
            v.addEventListener('seeked', () => requestAnimationFrame(() => done()), {once: true}); v.currentTime = t; })""",
                      second)
        path = OUT_DIR / f"{name}.png"
        page.screenshot(path=str(path))
        print(f"  {path.relative_to(ROOT_DIR)}")
    page.keyboard.press("Escape")
    page.goto(f"{base}/?intro=0")
    wait_idle(page, 2)
    path = OUT_DIR / "0_accueil_1920x1080.png"
    page.screenshot(path=str(path))
    print(f"  {path.relative_to(ROOT_DIR)}")
    page.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ResNet50",
                        help="architecture choisie dans la liste simple pour Prédiction / Tri (Grad-CAM visible)")
    parser.add_argument("--extra-models", nargs="*", default=["PatchCore"],
                        help="autres architectures pour des captures supplémentaires de la Prédiction")
    parser.add_argument("--eval-model", default="resnet50_20261124_105318.keras",
                        help="modèle affiché en haut de la page Évaluation (nom de fichier)")
    parser.add_argument("--lot-size", type=int, default=6)
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    port = free_port()
    server = start_streamlit(port)
    base = f"http://127.0.0.1:{port}"
    lot = (sorted((PREPARED_DIR / "test" / "def_front").glob("*.png"))[:args.lot_size // 2]
           + sorted((PREPARED_DIR / "test" / "ok_front").glob("*.png"))[:args.lot_size - args.lot_size // 2])
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
            capture_intro(browser, base)
            for name, path, height in (("0_accueil", "", 1100), ("1_donnees", "Donnees", 1000),
                                       ("2_preparation", "Preparation", 1000), ("3_entrainement", "Entrainement", 1700),
                                       ("4_evaluation", "Evaluation", 3600), ("7_annotation", "Annotation", 1600)):
                page.goto(f"{base}/{path}?intro=0")
                wait_idle(page, 2)
                if path == "Evaluation":
                    box = page.locator('[data-testid="stMain"] [data-testid="stSelectbox"]').first
                    box.click()
                    page.keyboard.type(args.eval_model)
                    page.keyboard.press("Enter")
                    wait_idle(page, 2)
                shot(page, name, height)

            for model in [args.model, *args.extra_models]:
                tag = model.split(" ")[0].lower()
                for kind, image in (("defaut", DEFECT_IMAGE), ("bonne", GOOD_IMAGE)):
                    page.set_viewport_size({"width": 1440, "height": 1000})
                    page.goto(f"{base}/Prediction?intro=0")
                    wait_idle(page)
                    select_model(page, model)
                    page.set_input_files('[data-testid="stFileUploader"] input[type="file"]', str(image))
                    wait_idle(page, 3)
                    shot(page, f"5_prediction_{kind}_{tag}", 1500)

            page.set_viewport_size({"width": 1440, "height": 1000})
            page.goto(f"{base}/Tri_lot?intro=0")
            wait_idle(page)
            select_model(page, args.model)
            page.set_input_files('[data-testid="stFileUploader"] input[type="file"]', [str(p) for p in lot])
            wait_idle(page)
            page.get_by_role("button", name="Trier ces images").click()
            wait_idle(page, 3)
            shot(page, "6_tri_lot", 1900)
            browser.close()
    finally:
        server.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
