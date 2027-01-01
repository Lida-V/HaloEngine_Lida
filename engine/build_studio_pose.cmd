@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "DIR=%~dp0..\work\studio_pose"
if not exist "%DIR%" mkdir "%DIR%"
pushd "%DIR%" || exit /b 1
cl /nologo /O2 /std:c++17 /EHsc /utf-8 /LD "%~dp0studio_pose.cpp" /link /OUT:studio_pose.dll
set R=%errorlevel%
popd
exit /b %R%
