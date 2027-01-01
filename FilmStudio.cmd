@echo off
cd /d "%~dp0"
python -X utf8 -m halo film-studio %*
if errorlevel 1 pause
