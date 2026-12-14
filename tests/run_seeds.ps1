# Robustesse (tâche 3) : ResNet50 et YOLO11n-cls avec 3 seeds (400 images/classe, 10 époques).
# Pour chaque seed s : nouveau tirage des 400 images (--sample-seed s) ET nouvelle seed d'entraînement (--seed s).
# La validation et le test ne changent pas (seed 42). À la fin, la préparation d'origine est remise.
#   powershell -ExecutionPolicy Bypass -File tests\run_seeds.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$python = ".\.venv\Scripts\python.exe"
$dataset = "data\kaggle\datasets\ravirajsinh45\real-life-industrial-dataset-of-casting-product\versions\2"
foreach ($seed in 1, 2, 3) {
    Write-Output "########## seed $seed ##########"
    & $python -m tests.run_pipeline --dataset $dataset --max 400 --epochs 10 --archs ResNet50 YOLO11n-cls `
        --seed $seed --sample-seed $seed
}
Write-Output "########## préparation d'origine (400 images/classe, seed 42) ##########"
& $python -m tests.run_pipeline --dataset $dataset --max 400 --sample-seed 42 --archs
