@echo off
cd /d "%~dp0"
if not exist "backend\.venv\Scripts\python.exe" (
  echo The demo is not installed yet. Run:  py demo.py setup
  pause
  exit /b 1
)
"backend\.venv\Scripts\python.exe" demo.py
pause
