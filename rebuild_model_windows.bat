@echo off
REM Runs the full notebook on THIS machine so the saved pipeline (.joblib) matches this platform.
REM Takes about 5-10 minutes. Output notebook: AAI4001_FinalProject_Group7_IndustrialML_local_run.ipynb
cd /d "%~dp0"
call .venv\Scripts\activate.bat
pip install -q nbconvert ipykernel
echo Running the notebook top to bottom (this takes several minutes)...
jupyter nbconvert --to notebook --execute AAI4001_FinalProject_Group7_IndustrialML.ipynb --output AAI4001_FinalProject_Group7_IndustrialML_local_run.ipynb --ExecutePreprocessor.timeout=3600 --ExecutePreprocessor.kernel_name=python3
if errorlevel 1 (
  echo.
  echo The notebook run FAILED. Copy the error above and send it to Claude.
) else (
  echo.
  echo Done. AAI4001_FinalProject_Group7_pipeline.joblib has been regenerated on this machine.
  echo You can now start run_api.bat
)
pause
