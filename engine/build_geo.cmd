@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
pushd "%~dp0..\work\geo4\audit" || exit /b 1
cl /nologo /O2 /MT /EHsc /std:c++17 /LD /DNDEBUG simplifier.cpp /link /EXPORT:meshopt_simplifyWithAttributes /OUT:..\local\halo_meshopt.dll /IMPLIB:halo_meshopt.lib
set R=%ERRORLEVEL%
popd
if "%R%"=="0" call "%~dp0build_contact.cmd"
if errorlevel 1 exit /b 1
exit /b %R%
