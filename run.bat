@echo off
setlocal
cd /d "%~dp0"
if exist ".venv315\Scripts\python.exe" goto checkvenv
py -3.15 -m venv .venv315
if not errorlevel 1 goto checkvenv
python -c "import sys; sys.exit(sys.version_info[:2] != (3,15))"
if errorlevel 1 goto versionfail
python -m venv .venv315
if errorlevel 1 goto fail
:checkvenv
.venv315\Scripts\python.exe -c "import sys; print(sys.version); sys.exit(sys.version_info[:2] != (3,15))"
if errorlevel 1 goto versionfail
.venv315\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto fail
.venv315\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
if errorlevel 1 goto fail
.venv315\Scripts\python.exe -m pip check
if errorlevel 1 goto fail
.venv315\Scripts\python.exe -c "import streamlit, pandas, numpy, scipy, sklearn, pyarrow, matplotlib, plotly, joblib, graphviz; print('Dependency imports OK')"
if errorlevel 1 goto fail
.venv315\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto fail
exit /b 0
:versionfail
echo Python 3.15 is required. Use standard CPython 3.15 x64. If .venv315 is invalid, rename it and run again.
pause
exit /b 1
:fail
echo Installation or startup failed. For SSL errors, sync Windows date/time,
echo update trusted certificates via Windows Update, and check network/proxy.
echo See README.md. SSL verification has NOT been disabled.
pause
exit /b 1
