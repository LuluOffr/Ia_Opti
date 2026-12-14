# Intro animée

Intro réalisée par **Kevin Downey Junior** : lopin chauffé, pilon, roue qui refroidit, icône à viseur rouge,
plongée dans l'alésage, puis fondu sur le fond blanc de l'app.

- `static/intro.mp4` : la vidéo jouée par l'app (H.264, 1920×1080, 60 i/s, 8 s, 1,8 Mo, sans son, déjà
  optimisée pour le web) et `static/intro_poster.jpg` (première image, affichée pendant le chargement).
  Elles sont fournies par Kevin : ne pas les réencoder.
- `forge_intro.py` : le code de l'animation (PySide6), outil de rendu **hors ligne** que l'app n'importe pas.
  **Attention** : c'est encore l'ancienne version (fond sombre, titre « Fonderie QC », interface factice à la
  fin). Elle ne correspond pas à `static/intro.mp4`. Kevin doit fournir le code de sa nouvelle version.

## Remplacer la vidéo

Remplacer `static/intro.mp4` (et `static/intro_poster.jpg`) par les nouveaux fichiers : rien d'autre à changer.
Recommandations : H.264 `yuv420p`, lecture progressive (`+faststart`), moins de 4 Mo, fin sur fond blanc.

## Régénérer une vidéo avec forge_intro.py (ancienne version)

```powershell
python -m venv .venv-intro
.\.venv-intro\Scripts\python.exe -m pip install -r outils\intro\requirements-intro.txt
.\.venv-intro\Scripts\python.exe outils\intro\forge_intro.py --render intro_brut.mp4 --size 1920x1080 --fps 60
$ff = .\.venv-intro\Scripts\python.exe -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"
& $ff -y -i intro_brut.mp4 -c:v libx264 -preset slow -crf 24 -pix_fmt yuv420p -movflags +faststart -an static\intro.mp4
```

L'app joue `static/intro.mp4` au premier affichage de chaque session (et sur « Revoir l'intro »).
