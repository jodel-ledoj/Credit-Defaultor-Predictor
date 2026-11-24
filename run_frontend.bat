@echo off
REM Starts the Streamlit frontend (opens in your browser). Start run_api.bat first.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
streamlit run AAI4001_FinalProject_Group7_frontend.py
pause
