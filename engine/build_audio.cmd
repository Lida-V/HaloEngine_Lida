@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "DEST=%~dp0..\bin"
if not exist "%DEST%" mkdir "%DEST%"
set "OUT=%TEMP%\halo_audio_%RANDOM%%RANDOM%"
mkdir "%OUT%" || exit /b 1
pushd "%OUT%"
set "PF=%~dp0pffft"
cl /nologo /utf-8 /std:c11 /MD /O2 /DNDEBUG /DPFFFT_COMMON_NO_DOUBLE /DPFFFT_STATIC_DEFINE /I"%PF%\include\pffft" /c "%PF%\src\pffft.c" "%PF%\src\pffft_common.c" || exit /b 1
cl /nologo /utf-8 /std:c++17 /MD /O2 /EHsc /LD /W4 /DPFFFT_STATIC_DEFINE /I"%PF%\include\pffft" "%~dp0halo_audio_mix.cpp" "%~dp0halo_echo.cpp" "%~dp0halo_audio_fft.cpp" pffft.obj pffft_common.obj /Fehalo_audio_mix.dll
if errorlevel 1 exit /b 1
copy /y "halo_audio_mix.dll" "%DEST%\halo_audio_mix.dll" >nul || exit /b 1
copy /y "%PF%\NOTICE.txt" "%DEST%\halo_audio_mix.NOTICE.txt" >nul || exit /b 1
popd
