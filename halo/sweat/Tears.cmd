@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
python -X utf8 -m halo sweat --gui --tears-only
if errorlevel 1 pause
popd
