@echo off
cd /d "%~dp0"
python angles_main.py %*
if errorlevel 1 pause
