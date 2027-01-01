@echo off
setlocal
pushd "%~dp0"
python -B -m halo world-studio %*
if errorlevel 1 pause
popd
