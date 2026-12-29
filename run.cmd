@echo off
cd /d "%~dp0"
if not exist "runtime\main\Scripts\pythonw.exe" (echo Run setup.ps1 first. See README.md. & pause & exit /b 1)
start "" "runtime\main\Scripts\pythonw.exe" "app\app.py"
