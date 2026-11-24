@echo off
REM One-time setup: creates a virtual environment and installs pinned dependencies.
cd /d "%~dp0"
python --version
python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
echo Setup complete. Next: run_api.bat, then run_frontend.bat in a second window.
pause
