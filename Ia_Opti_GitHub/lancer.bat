@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Lancez d'abord installer.bat.
  pause
  exit /b 1
)
echo L'application s'ouvre dans le navigateur. Fermez cette fenetre pour l'arreter.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
