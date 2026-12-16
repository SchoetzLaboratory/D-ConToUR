@echo off
REM D-ConToUR — Windows launcher
REM Double-click this file to start the app.

cd /d "%~dp0"
echo Installing / updating dependencies ...
python -m pip install -q -r requirements.txt
echo Starting D-ConToUR ...
python -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
pause
