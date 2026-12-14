# Entraînement complet de nuit (4 architectures sur tout le train Kaggle, l'une après l'autre).
# Lancement (PowerShell, depuis n'importe où) :
#   powershell -ExecutionPolicy Bypass -File C:\Users\embor\Projets\Ia-Optimisation\tests\run_overnight.ps1
# Options transmises au script Python, par exemple :  ... run_overnight.ps1 --archs YOLO11n-cls MobileNetV2
# Le PC ne se met pas en veille pendant l'exécution (l'écran peut s'éteindre). Laisser le chargeur branché.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
. .\.venv\Scripts\Activate.ps1
$env:PYTHONIOENCODING = "utf-8"
python -m tests.run_overnight @args
Write-Output "Récapitulatif : rapport\recap_entrainement_complet.md"
