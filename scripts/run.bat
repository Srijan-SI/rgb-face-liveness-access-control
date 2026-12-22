@echo off
REM One-click Windows auto-setup and launch script for
REM RGB Face Liveness & Biometric Office Access Control.

setlocal
cd /d "%~dp0.."

where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo Error: Python 3.10+ is required and must be on PATH.
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        echo [0/3] Creating local .env from .env.example ...
        copy /Y ".env.example" ".env" >nul
    )
)

if not exist "venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment in .\venv ...
    python -m venv venv
    if %ERRORLEVEL% NEQ 0 (
        echo Failed to create virtual environment.
        pause
        exit /b 1
    )
)

"venv\Scripts\python.exe" -c "import flask, deepface, cv2, pandas, tf_keras, sqlalchemy, dotenv" >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [2/3] Installing production dependencies from requirements.txt ...
    "venv\Scripts\python.exe" -m pip install --upgrade pip
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if %ERRORLEVEL% NEQ 0 (
        echo Failed to install dependencies.
        pause
        exit /b 1
    )
) else (
    echo [2/3] Production dependencies verified in .\venv.
)

echo [3/3] Launching RGB Biometric Office Access Control on http://127.0.0.1:5001 ...
"venv\Scripts\python.exe" app.py %*
endlocal
