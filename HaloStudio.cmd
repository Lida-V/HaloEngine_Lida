@echo off
setlocal
pushd "%~dp0"
python -X utf8 -m halo.ui.hub %*
if errorlevel 1 pause
popd
endlocal
