@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" song_analyzer_app.py
) else (
    python song_analyzer_app.py
)
pause
