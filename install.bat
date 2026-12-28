@echo off
REM PTUT Guard AI — Install dependencies into a local virtual environment
REM Run once on a fresh copy of the project

cd /d "%~dp0"

echo [PTUT] Creating virtual environment...
python -m venv .venv
if errorlevel 1 (
    echo [PTUT] ERROR: 'python' not found in PATH.
    echo [PTUT] Install Python 3.10-3.12 from https://python.org and check "Add to PATH".
    pause
    exit /b 1
)

echo [PTUT] Upgrading pip...
.\.venv\Scripts\python.exe -m pip install --upgrade pip

echo [PTUT] Installing Python packages from requirements.txt...
.\.venv\Scripts\pip.exe install -r requirements.txt
if errorlevel 1 (
    echo [PTUT] WARNING: Some packages failed. If you have an NVIDIA GPU, you may need:
    echo [PTUT]   .\.venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    echo [PTUT]   .\.venv\Scripts\pip.exe install onnxruntime-gpu
    pause
    exit /b 1
)

echo.
echo [PTUT] Install complete!
echo [PTUT] You can now run:  .\run.bat
pause