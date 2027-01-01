@echo off
setlocal
pushd "%~dp0"
python -m halo vfx projects/vfx_break/rift.json --live --crater
if errorlevel 1 pause
popd
endlocal
