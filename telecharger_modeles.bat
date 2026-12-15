@echo off
chcp 65001 >nul
cd /d "%~dp0"
rem Telecharge les modeles lourds (VGG16, ResNet50 : environ 600 Mo) des Releases GitHub v2 et v3 dans artifacts\.
rem Les fichiers deja presents avec la bonne taille ne sont pas retelecharges.
if not exist ".venv\Scripts\python.exe" (
  echo L'environnement .venv est absent : lancez d'abord installer.bat.
  if not "%~1"=="nopause" pause
  exit /b 1
)
".venv\Scripts\python.exe" outils\telecharger_modeles.py
set "CODE=%errorlevel%"
if not "%~1"=="nopause" pause
exit /b %CODE%
