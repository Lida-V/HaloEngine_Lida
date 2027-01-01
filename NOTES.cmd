@echo off
setlocal
pushd "%~dp0"
set "P=%~1"
if "%P%"=="" set "P=projects\lida"
python -X utf8 -W ignore -m halo notes "%P%"
if errorlevel 1 pause
popd
endlocal
