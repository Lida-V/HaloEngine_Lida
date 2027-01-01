@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "DEST=%~dp0..\work\EI03\native\target\release"
if "%~1"=="--parallel" set "DEST=%~dp0..\work\EI16\parallel\release"
if "%~1"=="--trial" (
  if not exist "%~dp0..\work\EI16\trial" mkdir "%~dp0..\work\EI16\trial"
  copy /Y "%DEST%\rapier3d_f64_ffi.dll*" "%~dp0..\work\EI16\trial\" >nul || exit /b 1
  set "DEST=%~dp0..\work\EI16\trial"
)
pushd "%DEST%" || exit /b 1
cl /nologo /LD /O2 /utf-8 /std:c++17 /EHsc /I"%~dp0..\work\EI03\native\bindings\c\include" "%~dp0halo_rapier.cpp" rapier3d_f64_ffi.dll.lib /Fe:halo_rapier.dll
set RC=%ERRORLEVEL%
popd
exit /b %RC%
