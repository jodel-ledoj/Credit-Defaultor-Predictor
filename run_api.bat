@echo off
REM Starts the FastAPI backend at http://127.0.0.1:8000  (docs at /docs)
cd /d "%~dp0"
call .venv\Scripts\activate.bat
uvicorn AAI4001_FinalProject_Group7_fastapi:app --reload
pause
