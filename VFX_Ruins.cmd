@echo off
setlocal
pushd "%~dp0"
if not exist bin\halo_rubble.dll call engine\build_rubble.cmd
python -m halo vfx projects/vfx_ruins/project.json --live --demolition
if errorlevel 1 pause
popd
endlocal
