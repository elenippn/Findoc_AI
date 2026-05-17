@echo off
echo FinDoc AI - Starting...
echo.

REM Check if venv exists
if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate venv
call venv\Scripts\activate.bat

REM Install dependencies
echo Installing dependencies...
pip install -r requirements.txt --quiet

REM Launch app
echo.
echo Starting FinDoc AI on http://localhost:8501
echo.
streamlit run app.py --server.port 8501 --server.headless false
