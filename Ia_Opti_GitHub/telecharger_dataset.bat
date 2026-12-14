@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lancez d'abord installer.bat.
  pause
  exit /b 1
)
echo Telechargement du dataset Kaggle (environ 100 Mo, sans compte Kaggle) ...
set "KAGGLEHUB_CACHE=%~dp0data\kaggle"
".venv\Scripts\python.exe" -c "import kagglehub; print('Dossier a indiquer dans la page Donnees :'); print(kagglehub.dataset_download('ravirajsinh45/real-life-industrial-dataset-of-casting-product'))"
pause
