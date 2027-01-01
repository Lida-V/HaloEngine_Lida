@echo off
cd /d "%~dp0"
if "%~1"=="" (
  python -m halo.acoustics.studio projects/sound_studio --open
) else (
  python -m halo.acoustics.studio "%~1" --open
)
pause
