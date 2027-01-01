@echo off
cd /d "%~dp0"
python -m halo motion-studio --gui %*
if errorlevel 1 pause
