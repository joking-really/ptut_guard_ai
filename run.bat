@echo off
REM PTUT Guard AI — Run launcher
REM Usage: double-click this file or run from cmd/powershell

cd /d "%~dp0"

if not exist ".venv" (
    echo [PTUT] Virtual environment not found. Running install.bat first...
    call install.bat
    if errorlevel 1 (
        echo [PTUT] Install failed. Press any key to exit.
        pause
        exit /b 1
    )
)

echo [PTUT] Starting PTUT Guard AI...
echo [PTUT] Dashboard will open at http://127.0.0.1:8000
echo [PTUT] Press Ctrl+C in this window to stop.
echo.

.\.venv\Scripts\python.exe app.py

pause