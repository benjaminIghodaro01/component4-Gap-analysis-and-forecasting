@echo off
setlocal
cd /d "%~dp0"
if not exist .venv python -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
python -m pytest
if errorlevel 1 exit /b 1
python run_gap_analysis.py
if errorlevel 1 exit /b 1
python make_reports.py
if errorlevel 1 exit /b 1
endlocal
