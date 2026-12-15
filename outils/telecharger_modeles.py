"""Télécharge les modèles lourds (VGG16, ResNet50) des Releases GitHub v2 et v3 dans artifacts/.

Usage : .venv\\Scripts\\python.exe outils\\telecharger_modeles.py   (ou double-clic sur telecharger_modeles.bat)
Un fichier déjà présent avec la bonne taille n'est pas retéléchargé. Chaque fichier est d'abord
écrit en .part puis renommé, ce qui évite un modèle tronqué si le téléchargement est interrompu.
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "artifacts"
BASE_URL = "https://github.com/LuluOffr/Ia_Opti/releases/download/"

# (nom du fichier, taille attendue en octets) : les 20 fichiers de la Release v2 (400 images par classe)
FILES_V2 = [
    ("vgg16_20261124_102521.keras", 59476984),
    ("vgg16_20261124_102521.json", 2509),
    ("vgg16_20261124_102521.eval.json", 93808),
    ("vgg16_20261124_102521.val.json", 126507),
    ("resnet50_20261124_105318.keras", 97114674),
    ("resnet50_20261124_105318.json", 2526),
    ("resnet50_20261124_105318.eval.json", 93849),
    ("resnet50_20261124_105318.val.json", 126747),
    ("resnet50_20261214_131456.keras", 97114674),
    ("resnet50_20261214_131456.json", 2549),
    ("resnet50_20261214_131456.eval.json", 93912),
    ("resnet50_20261214_131456.val.json", 126626),
    ("resnet50_20261214_132700.keras", 97114674),
    ("resnet50_20261214_132700.json", 2577),
    ("resnet50_20261214_132700.eval.json", 93818),
    ("resnet50_20261214_132700.val.json", 126489),
    ("resnet50_20261214_133935.keras", 97114674),
    ("resnet50_20261214_133935.json", 2581),
    ("resnet50_20261214_133935.eval.json", 93888),
    ("resnet50_20261214_133935.val.json", 126590),
]

# Les 8 fichiers de la Release v3 (dataset complet : 5 638 images d'entraînement, seed 42)
FILES_V3 = [
    ("vgg16_20261215_015930.keras", 59476984),
    ("vgg16_20261215_015930.json", 2615),
    ("vgg16_20261215_015930.eval.json", 93032),
    ("vgg16_20261215_015930.val.json", 125425),
    ("resnet50_20261215_003927.keras", 97114674),
    ("resnet50_20261215_003927.json", 2634),
    ("resnet50_20261215_003927.eval.json", 92759),
    ("resnet50_20261215_003927.val.json", 125320),
]

RELEASES = {"v2": FILES_V2, "v3": FILES_V3}


def download(tag, name, size):
    target = DEST / name
    if target.exists() and target.stat().st_size == size:
        print(f"  déjà présent  {name}")
        return True
    part = target.with_name(name + ".part")
    print(f"  téléchargement {name} ({size / 1e6:.1f} Mo) ...", flush=True)
    try:
        with urllib.request.urlopen(f"{BASE_URL}{tag}/{name}", timeout=60) as resp, open(part, "wb") as out:
            done, step = 0, 0
            while chunk := resp.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if size > 20e6 and done * 10 // size > step:
                    step = done * 10 // size
                    print(f"      {min(step * 10, 100)} %", flush=True)
    except OSError as exc:
        part.unlink(missing_ok=True)
        print(f"  ERREUR {name} : {exc}")
        return False
    if part.stat().st_size != size:
        print(f"  ERREUR {name} : taille {part.stat().st_size} au lieu de {size} octets")
        part.unlink()
        return False
    part.replace(target)
    return True


def main():
    DEST.mkdir(exist_ok=True)
    failed = []
    for tag, files in RELEASES.items():
        total = sum(s for _, s in files)
        print(f"Modèles de la Release {tag} : {len(files)} fichiers, {total / 1e6:.0f} Mo au total")
        failed += [name for name, size in files if not download(tag, name, size)]
    if failed:
        print(f"\n{len(failed)} fichier(s) en échec : {', '.join(failed)}")
        print("Vérifiez la connexion internet puis relancez : les fichiers déjà complets sont conservés.")
        return 1
    print("\nTous les modèles des Releases v2 et v3 sont présents et ont la bonne taille.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
