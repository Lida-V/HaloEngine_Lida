@echo off
setlocal
pushd "%~dp0"
if "%~1"=="" (
    python -X utf8 -m halo.modelkit desk
) else (
    python -X utf8 -m halo.modelkit desk "%~1"
)
if errorlevel 1 pause
popd
endlocal
