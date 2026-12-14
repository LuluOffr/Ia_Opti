@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lancez d'abord installer.bat.
  pause
  exit /b 1
)
echo === Dataset Kaggle + preparation de reference (seed 42) : seulement pour entrainer ou evaluer ===
set "KAGGLEHUB_CACHE=%~dp0data\kaggle"
".venv\Scripts\python.exe" outils\preparer_dataset.py
set "CODE=%errorlevel%"
echo.
if "%CODE%"=="0" echo Termine : les pages Evaluation, Entrainement et Annotation sont pretes.
if "%CODE%"=="2" echo Termine AVEC AVERTISSEMENT : voir le message ci-dessus.
if not "%CODE%"=="0" if not "%CODE%"=="2" echo ECHEC : verifiez la connexion internet puis relancez telecharger_dataset.bat.
pause
exit /b %CODE%
