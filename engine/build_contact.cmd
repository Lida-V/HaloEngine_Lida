@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist "%~dp0..\work\geo4\local" mkdir "%~dp0..\work\geo4\local"
pushd "%~dp0..\work\geo4\local" || exit /b 1
cl /nologo /utf-8 /O2 /MT /EHsc /std:c++17 /LD "..\..\..\engine\halo_contact.cpp" /Fehalo_contact.dll
set R=%ERRORLEVEL%
popd
exit /b %R%
