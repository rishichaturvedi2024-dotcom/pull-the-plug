@echo off
rem Double-click this file to set up the project and open the dashboard.
cd /d "%~dp0"

if not exist .venv (
    echo Making a private place for this project's libraries ...
    python -m venv .venv || goto :problem
)
call .venv\Scripts\activate.bat

python -c "import torch, transformers, fastapi, uvicorn, websockets, psutil" 2>nul
if errorlevel 1 (
    echo Installing the libraries. This takes a few minutes the first time ...
    python -m pip install -r requirements.txt || goto :problem
)

if not exist model\model.safetensors (
    echo Downloading the language model, about 1 GB ...
    python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B-Instruct', local_dir='model')" || goto :problem
)

echo.
echo The dashboard opens in your browser. Keep this window open while you use it.
echo Press Ctrl+C here to stop.
echo.
start "" /b cmd /c "timeout /t 4 /nobreak >nul & start http://127.0.0.1:8000"
python -m web.server
if errorlevel 1 goto :problem
exit /b

:problem
echo.
echo Something went wrong. The lines above say what.
pause
