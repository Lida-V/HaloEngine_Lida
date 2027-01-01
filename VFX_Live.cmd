@echo off
setlocal
pushd "%~dp0"
if exist "projects\vfx_live\play.display.json" (
    python -m halo play projects/vfx_live
) else (
    python -m halo play projects/vfx_live --quality standard
)
if errorlevel 1 pause
popd
endlocal
