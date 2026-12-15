@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-semantic.txt
if errorlevel 1 goto :fail
.venv\Scripts\python.exe download_model.py
if errorlevel 1 goto :fail
echo Semantic model ready. Start run.bat.
pause
exit /b 0
:fail
echo Installation failed. Check internet connection and Python.
pause
exit /b 1
