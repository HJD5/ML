@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    python -m venv .venv
    if errorlevel 1 goto :fail
)
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto :fail
.venv\Scripts\python.exe serve.py
goto :eof
:fail
echo Ошибка запуска. Проверьте Python и подключение к интернету.
pause
