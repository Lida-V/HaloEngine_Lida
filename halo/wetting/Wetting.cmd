@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
python -X utf8 -m halo.wetting --gui
if errorlevel 1 pause
popd
