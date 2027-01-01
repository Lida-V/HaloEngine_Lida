@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~dp0.."
if not exist bin mkdir bin
cl /nologo /utf-8 /O2 /fp:precise /MT /EHsc /std:c++17 /LD engine\halo_overlap.cpp /Fobin\halo_overlap.obj /Febin\halo_overlap.dll
set R=%ERRORLEVEL%
popd
exit /b %R%
