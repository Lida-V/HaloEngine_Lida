@echo off
setlocal
set "PYTHONPATH=%~dp0"
python -P -m halo %*
exit /b %errorlevel%
