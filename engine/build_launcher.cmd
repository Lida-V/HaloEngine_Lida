@echo off
rem Build bin/launcher/halo_launcher.exe, the start program copied into every built game. ASCII only.
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS echo Visual Studio C++ not found& exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set OUT=%TEMP%\halo_launcher_%RANDOM%%RANDOM%
mkdir "%OUT%" || exit /b 1
pushd "%~dp0"
if not exist "%~dp0..\bin\launcher" mkdir "%~dp0..\bin\launcher"
cl /nologo /utf-8 /std:c++17 /O2 /EHsc /MT /W3 launcher.cpp /Fo"%OUT%\\" /Fe"%OUT%\halo_launcher.exe" /link /SUBSYSTEM:WINDOWS /MANIFEST:EMBED /MANIFESTINPUT:launcher.manifest /MANIFESTUAC:NO /Brepro /NOIMPLIB /NOEXP
set R=%ERRORLEVEL%
if "%R%"=="0" copy /y "%OUT%\halo_launcher.exe" "%~dp0..\bin\launcher\halo_launcher.exe" >nul
if errorlevel 1 set R=1
popd
rmdir /s /q "%OUT%"
exit /b %R%
