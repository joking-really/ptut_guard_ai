@echo off
title PTUT Guard AI — Demonstration Launcher
cd /d "%~dp0"
echo ===================================================
echo   PTUT Guard AI -- Campus Surveillance System
echo   Launching Demonstration Build...
echo ===================================================
echo.

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo [WARNING] Virtual environment .venv not found. Running with global python...
)

python app.py
pause
