@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "DEST=%~dp0..\bin"
if not exist "%DEST%" mkdir "%DEST%"
set "OUT=%TEMP%\halo_hearing_%RANDOM%%RANDOM%"
mkdir "%OUT%" || exit /b 1
pushd "%OUT%"
cl /nologo /utf-8 /std:c++17 /MD /O2 /EHsc /LD /W4 "%~dp0halo_hearing.cpp" /Fehalo_hearing.dll
if errorlevel 1 exit /b 1
copy /y "halo_hearing.dll" "%DEST%\halo_hearing.dll" >nul || exit /b 1
popd
