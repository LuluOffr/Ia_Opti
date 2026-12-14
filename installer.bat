@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Installation du projet (a faire une seule fois, 10 a 20 min, environ 3,5 Go) ===
set "PY="
py -3.12 -c "" >nul 2>nul && set "PY=py -3.12"
if not defined PY set "PY=python"
%PY% --version
if errorlevel 1 (
  echo.
  echo Python est introuvable. Installez Python 3.12 depuis https://www.python.org/downloads/
  echo en cochant "Add python.exe to PATH", puis relancez installer.bat.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creation de l'environnement .venv ...
  %PY% -m venv .venv
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
echo Installation de PyTorch (version processeur, environ 200 Mo) ...
rem Option GPU NVIDIA (accelere YOLO et PatchCore, environ 3 Go) : remplacer la ligne suivante par
rem   ".venv\Scripts\python.exe" -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
".venv\Scripts\python.exe" -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto erreur
echo Installation des autres bibliotheques ...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto erreur
echo.
echo Telechargement des modeles VGG16 et ResNet50 (Release GitHub v2, environ 450 Mo) ...
call "%~dp0telecharger_modeles.bat" nopause
if errorlevel 1 (
  echo ATTENTION : des modeles n'ont pas pu etre telecharges. L'application fonctionne
  echo avec les modeles legers ; relancez telecharger_modeles.bat plus tard pour completer.
)
echo.
echo Installation terminee. Double-cliquez sur lancer.bat pour ouvrir l'application.
echo Remarques :
echo  - PatchCore telecharge une seule fois les poids WideResNet50 (environ 130 Mo) a sa premiere utilisation.
echo  - Facultatif, pour refaire les captures du rapport :
echo      .venv\Scripts\python.exe -m pip install -r requirements-rapport.txt
echo      .venv\Scripts\python.exe -m playwright install chromium
pause
exit /b 0
:erreur
echo.
echo L'installation a echoue. Verifiez la connexion internet et que Python est en version 3.12.
pause
exit /b 1
