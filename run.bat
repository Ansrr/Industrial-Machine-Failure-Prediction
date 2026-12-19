@echo off
setlocal
cd /d "%~dp0"

echo === Machine Failure Prediction ===

if not exist ".venv\Scripts\python.exe" (
    echo Creating the Python environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :error
)

".venv\Scripts\python.exe" -c "import pandas, sklearn, streamlit, plotly, joblib" >nul 2>&1
if errorlevel 1 (
    echo Installing project packages. This is only needed on the first run...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :error
)

if not exist "artifacts\machine_failure_model.joblib" (
    echo Training the models for the first run...
    ".venv\Scripts\python.exe" train_model.py
    if errorlevel 1 goto :error
)

if not exist "artifacts\results.json" (
    echo Creating the model results for the first run...
    ".venv\Scripts\python.exe" train_model.py
    if errorlevel 1 goto :error
)

echo Starting the dashboard...
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto :error
goto :end

:error
echo.
echo The project could not start. Check the message above.
pause

:end
endlocal
