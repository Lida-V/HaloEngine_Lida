@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "TMPBUILD=%TEMP%\halo_contact_build_%RANDOM%"
mkdir "%TMPBUILD%" || exit /b 1
if not exist "%~dp0..\bin" mkdir "%~dp0..\bin"
pushd "%TMPBUILD%" || exit /b 1
cl /nologo /utf-8 /O2 /MT /EHsc /std:c++17 /LD "%~dp0halo_contact.cpp" /Fehalo_contact.dll
set R=%ERRORLEVEL%
popd
if %R%==0 (
  copy /Y "%TMPBUILD%\halo_contact.dll" "%~dp0..\bin\halo_contact.dll" >nul || set R=%ERRORLEVEL%
  if exist "%~dp0..\work\geo4\local" copy /Y "%TMPBUILD%\halo_contact.dll" "%~dp0..\work\geo4\local\halo_contact.dll" >nul
)
rmdir /S /Q "%TMPBUILD%" >nul 2>&1
exit /b %R%
