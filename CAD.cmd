@echo off
setlocal
pushd "%~dp0"
set "P=%~1"
set "N="
if "%P%"=="" (
    if not exist "work\cad_editor" mkdir "work\cad_editor"
    if not exist "work\cad_editor\cad.json" copy "projects\cad_sample\cad.json" "work\cad_editor\cad.json" >nul
    set "P=work\cad_editor\cad.json"
)
if not exist "%P%" set "N=--new"
python -X utf8 -m halo.cad.desk "%P%" %N%
if errorlevel 1 pause
popd
endlocal
