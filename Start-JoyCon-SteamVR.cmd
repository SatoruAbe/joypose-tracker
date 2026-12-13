@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment missing. See README.md for setup.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" marker_imu_tracker.py --steamvr --gain 255
if errorlevel 1 pause
