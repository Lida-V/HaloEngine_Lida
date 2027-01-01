@echo off
setlocal
pushd "%~dp0"
if exist "work\vfx_editor\effect.json" (
    python -m halo vfx "work\vfx_editor\effect.json" --edit --out "work\vfx_editor"
) else (
    python -m halo vfx new --edit --out "work\vfx_editor"
)
if errorlevel 1 pause
popd
endlocal
