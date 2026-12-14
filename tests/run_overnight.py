"""Entraînement complet sans surveillance (de nuit) : les 4 architectures sur TOUT le train Kaggle.

    .\\tests\\run_overnight.ps1            (recommandé : active .venv et écrit la sortie dans le journal)
    .\\.venv\\Scripts\\python.exe -m tests.run_overnight [--epochs 10] [--archs ...] [--keep-full]

Déroulement :
1. préparation « complète » (toutes les images du train, validation et test inchangés -> même empreinte de
   test : les nouveaux modèles se comparent directement aux modèles à 400 images) ;
2. entraînement + évaluation de chaque architecture, du plus rapide au plus lent :
   YOLO11n-cls (GPU si disponible), MobileNetV2, ResNet50, VGG16. Si l'une échoue, on passe à la suivante ;
3. remise de la préparation d'origine (400 images par classe, seed 42), sauf avec --keep-full ;
4. récapitulatif rapport/recap_entrainement_complet.md (durées, métriques sur le test, erreurs).

Les modèles existants ne sont ni supprimés ni modifiés : chaque nouveau modèle a un nom horodaté, et le
script vérifie à la fin que les fichiers déjà présents dans artifacts/ n'ont pas changé.
Le PC est empêché de se mettre en veille pendant l'exécution (puis revient à la normale).
"""
import argparse
import ctypes
import logging
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from src.config import ARTIFACTS_DIR, ROOT_DIR, SEED

ORDER = ["YOLO11n-cls", "MobileNetV2", "ResNet50", "VGG16"]
DATASET = (ROOT_DIR / "data" / "kaggle" / "datasets" / "ravirajsinh45" / "real-life-industrial-dataset-of-casting-product"
           / "versions" / "2")
REPORT_DIR = ROOT_DIR / "rapport"
RECAP = REPORT_DIR / "recap_entrainement_complet.md"
LOG_DIR = REPORT_DIR / "logs"

log = logging.getLogger("overnight")


def keep_awake(enable: bool) -> None:
    """Windows : empêche la mise en veille tant que le script tourne (l'écran peut s'éteindre)."""
    if sys.platform != "win32":
        return
    es_continuous, es_system_required = 0x80000000, 0x00000001
    flags = es_continuous | es_system_required if enable else es_continuous
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def artifacts_snapshot() -> dict[str, tuple[int, float]]:
    return {str(p.relative_to(ARTIFACTS_DIR)): (p.stat().st_size, p.stat().st_mtime)
            for p in ARTIFACTS_DIR.rglob("*") if p.is_file()}


def minutes(seconds: float) -> str:
    return f"{int(seconds // 60)} min {int(seconds % 60):02d} s"


def prepare(max_per_class: int | None, sample_seed: int = SEED) -> dict:
    from src.repositories.workspace import save_source
    from src.services.datasets import find_dataset_root, inspect_dataset
    from src.services.preprocessing import prepare_dataset

    root = find_dataset_root(DATASET)
    if root is None:
        raise ValueError(f"Dataset introuvable dans {DATASET}")
    summary = inspect_dataset(root)
    save_source(summary)
    return prepare_dataset(summary, None, max_per_class, sample_seed=sample_seed)


def train_one(arch: str, epochs: int, defect_class: str) -> dict:
    from src.repositories.artifacts import load_model_bundle, save_evaluation
    from src.schemas import TrainingConfig
    from src.services.evaluation import evaluate_model
    from src.services.jobs import run_training
    from tests.run_pipeline import check_consistency

    started = time.perf_counter()
    path = run_training(TrainingConfig(arch, epochs, defect_class, seed=SEED),
                        lambda e, n, logs: log.info("  %s époque %d/%d %s", arch, e, n,
                                                    {k: round(v, 4) for k, v in logs.items()}),
                        lambda message: log.info("  %s : %s", arch, message))
    bundle = load_model_bundle(path)
    evaluation = evaluate_model(bundle)
    save_evaluation(path, evaluation)
    gap = check_consistency(bundle, evaluation, None)
    return {"model": path.name, "seconds": time.perf_counter() - started, "evaluation": evaluation,
            "metadata": bundle.metadata, "consistency_gap": gap}


def write_recap(results: dict, started_at: datetime, total: float, prep_seconds: float | None,
                artifacts_ok: bool, notes: list[str]) -> None:
    lines = [f"# Récapitulatif — entraînement complet du {started_at:%d/%m/%Y %H:%M}", "",
             f"Durée totale : {minutes(total)}"
             + (f" · préparation du dataset complet : {minutes(prep_seconds)}" if prep_seconds else ""), "",
             "| Architecture | Statut | Modèle | Images train | Époques | Durée entraînement | Durée totale "
             "| Appareil | Accuracy (seuil réglé) | AUC | Défauts acceptés | Bonnes rejetées "
             "| Défauts acceptés (3 issues) | % contrôle humain | Débit (pièces/s) |",
             "|---" * 15 + "|"]
    errors = []
    for arch in results:
        r = results[arch]
        if r.get("error"):
            lines.append(f"| {arch} | ÉCHEC | — | — | — | — | {minutes(r['seconds'])} | — | — | — | — | — | — | — | — |")
            errors.append(f"### {arch}\n\n```\n{r['error']}\n```")
            continue
        m, e = r["metadata"], r["evaluation"]
        t, three = e["tuned"], e["three_way"]
        lines.append(
            f"| {arch} | OK | `{r['model']}` | {m['train_images']} | {m['epochs_run']} | "
            f"{minutes(m['training_seconds'])} | {minutes(r['seconds'])} | {m.get('training_device', 'CPU')} | "
            f"{t['accuracy']:.2%} | {e['auc']:.4f} | {t['defects_accepted']} / {t['defects_total']} | "
            f"{t['good_rejected']} / {t['good_total']} | {three['defects_accepted']} | "
            f"{three['human_share']:.1%} | {e['throughput']:.0f} |")
    lines += ["", "Test officiel (715 pièces), seuil réglé sur la validation (rappel visé 99,5 %), facteur de doute 2.",
              "Les modèles apparaissent aussi dans le tableau de comparaison de l'app (page 4), à côté des modèles "
              "à 400 images par classe (même empreinte de test).", ""]
    lines.append("Modèles existants : " + ("**inchangés** (vérifié)." if artifacts_ok
                                           else "**ATTENTION : un fichier existant a changé, voir le journal.**"))
    gaps = [f"{a} {r['consistency_gap']:.1e}" for a, r in results.items() if "consistency_gap" in r]
    if gaps:
        lines.append("Cohérence évaluation = prédiction (écart max de P(défaut)) : " + ", ".join(gaps) + ".")
    lines += [f"- {n}" for n in notes]
    if errors:
        lines += ["", "## Erreurs", "", *errors]
    RECAP.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--archs", nargs="+", default=ORDER)
    parser.add_argument("--keep-full", action="store_true",
                        help="laisser la préparation complète à la fin (sinon : retour à 400 images/classe)")
    parser.add_argument("--skip-prepare", action="store_true", help="la préparation complète existe déjà")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="dossier du récapitulatif et du journal (défaut : rapport/) — utile pour un essai")
    args = parser.parse_args()

    global RECAP, LOG_DIR
    if args.out_dir:
        RECAP, LOG_DIR = args.out_dir / RECAP.name, args.out_dir / "logs"
    RECAP.parent.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()
    log_path = LOG_DIR / f"overnight_{started_at:%Y%m%d_%H%M}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.FileHandler(log_path, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    for noisy in ("tensorflow", "absl", "ultralytics", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    keep_awake(True)
    before = artifacts_snapshot()
    results: dict[str, dict] = {}
    notes: list[str] = [f"Journal : `{log_path}`"]
    t0 = time.perf_counter()
    prep_seconds = None
    try:
        from src.repositories.workspace import load_prepared
        from src.services.decision import find_defect_class

        if not args.skip_prepare:
            log.info("Préparation du dataset complet (toutes les images du train)…")
            t = time.perf_counter()
            manifest = prepare(None)
            prep_seconds = time.perf_counter() - t
            log.info("Préparation terminée en %s : %s", minutes(prep_seconds), manifest["recap"])
        manifest = load_prepared()
        if manifest is None:
            raise ValueError("Aucune préparation disponible.")
        if manifest.get("max_per_class"):
            notes.append(f"Attention : préparation limitée à {manifest['max_per_class']} images par classe.")
        defect_class = find_defect_class(list(manifest["recap"]))
        for arch in [a for a in ORDER if a in args.archs] + [a for a in args.archs if a not in ORDER]:
            log.info("===== %s =====", arch)
            t = time.perf_counter()
            try:
                results[arch] = train_one(arch, args.epochs, defect_class)
                tuned = results[arch]["evaluation"]["tuned"]
                log.info("%s terminé en %s : %s, défauts acceptés %d, bonnes rejetées %d", arch,
                         minutes(results[arch]["seconds"]), results[arch]["model"], tuned["defects_accepted"],
                         tuned["good_rejected"])
            except Exception:  # on continue avec l'architecture suivante
                results[arch] = {"error": traceback.format_exc(), "seconds": time.perf_counter() - t}
                log.error("%s a échoué :\n%s", arch, results[arch]["error"])
            write_recap(results, started_at, time.perf_counter() - t0, prep_seconds, True, notes)
    except Exception:
        notes.append("Erreur générale (préparation ?) :\n\n```\n" + traceback.format_exc() + "```")
        log.error(traceback.format_exc())
    finally:
        if not args.keep_full and not args.skip_prepare:
            try:
                log.info("Remise de la préparation d'origine (400 images par classe, seed %d)…", SEED)
                prepare(400, SEED)
                notes.append("Préparation d'origine remise (400 images par classe, seed 42).")
            except Exception:
                notes.append("Échec de la remise de la préparation d'origine : relancer la page Préparation.")
                log.error(traceback.format_exc())
        after = artifacts_snapshot()
        changed = [name for name, info in before.items() if after.get(name) != info]
        if changed:
            log.error("Fichiers existants modifiés ou supprimés : %s", changed)
        write_recap(results, started_at, time.perf_counter() - t0, prep_seconds, not changed, notes)
        keep_awake(False)
        log.info("Terminé. Récapitulatif : %s", RECAP)
    return 0 if results and not any(r.get("error") for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
