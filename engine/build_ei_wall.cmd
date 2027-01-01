@echo off
rem EI15 Windows-only optional build. Do not replace bin/halo_core.dll.
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "OUT=%~dp0..\work\EI16\wall"
if not exist "%OUT%" mkdir "%OUT%"
pushd "%~dp0"
cl /nologo /utf-8 /std:c++17 /O2 /EHsc /LD /W3 ei_wall.cpp halo_instances.cpp halo_sway.cpp halo_shape.cpp halo_sky.cpp halo_sound.cpp halo_hud.cpp halo_window.cpp /Fo"%OUT%\\" /Fd"%OUT%\\" /Fe"%OUT%\halo_core.dll" /link /IMPLIB:"%OUT%\halo_core.lib"
set R=%ERRORLEVEL%
popd
exit /b %R%
