@echo off
rem Build bin/halo_core.dll (Visual Studio C++ only). Keep this file ASCII: cmd.exe misreads UTF-8 comments.
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS echo Visual Studio C++ not found& exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set OUT=%TEMP%\halo_build_%RANDOM%%RANDOM%
if not exist "%OUT%" mkdir "%OUT%"
pushd "%~dp0"
rem "sdk" updates only the development game's DLL, leaving the minimal runtime alone.
if /i "%~1"=="sdk" goto sdk
if not exist "%~dp0..\bin" mkdir "%~dp0..\bin"
rem A DLL in use cannot be overwritten, but it can be renamed. Old ones are removed at the next build.
del /q "%~dp0..\bin\*.old" >nul 2>nul
set DEST=%~dp0..\bin
call :compile
if not "%R%"=="0" goto done
if /i "%~1"=="min" goto done
:sdk
set R=1
if /i not "%~1"=="sdk" set R=0
set WITH_SDK=
set FFX=%~dp0..\work\sdk\ffx
if exist "%FFX%\dx12\ffx_api_dx12.h" if exist "%FFX%\ffx_upscale.h" if exist "%FFX%\ffx_framegeneration.h" if exist "%FFX%\ffx_api_types.h" if exist "%FFX%\ffx_api.h" (
  set WITH_SDK=1
  set "CL=/DHALO_FFX %CL%"
  set "INCLUDE=%FFX%;%INCLUDE%"
)
set NGX=%~dp0..\work\sdk\ngx
if exist "%NGX%\nvsdk_ngx_s.lib" if exist "%NGX%\nvsdk_ngx_helpers_d3d.h" if exist "%NGX%\nvsdk_ngx.h" if exist "%NGX%\nvsdk_ngx_params.h" if exist "%NGX%\nvsdk_ngx_defs.h" (
  set WITH_SDK=1
  set "CL=/DHALO_NGX %CL%"
  set "INCLUDE=%NGX%;%INCLUDE%"
  set "LIB=%NGX%;%LIB%"
)
set NVAPI=%~dp0..\work\sdk\nvapi
if exist "%NVAPI%\amd64\nvapi64.lib" if exist "%NVAPI%\nvapi.h" if exist "%NVAPI%\License.txt" (
  set WITH_SDK=1
  set "CL=/DHALO_NVAPI %CL%"
  set "INCLUDE=%NVAPI%;%INCLUDE%"
  set "LIB=%NVAPI%\amd64;%LIB%"
)
if not defined WITH_SDK goto done
set DEST=%~dp0..\work\sdk\bin
if not exist "%DEST%" mkdir "%DEST%"
call :compile
:done
popd
exit /b %R%

:compile
cl /nologo /utf-8 /std:c++17 /O2 /EHsc /LD /W3 halo_core.cpp halo_instances.cpp halo_sway.cpp halo_shape.cpp halo_sky.cpp halo_sound.cpp halo_hud.cpp halo_window.cpp /Fo"%OUT%\\" /Fd"%OUT%\\" /Fe"%OUT%\halo_core.dll" /link /IMPLIB:"%OUT%\halo_core.lib"
set R=%ERRORLEVEL%
if not %R%==0 exit /b %R%
set OLD=halo_core.%RANDOM%%RANDOM%.old
copy /y "%OUT%\halo_core.dll" "%DEST%\halo_core.next" >nul
if errorlevel 1 set R=1
if not %R%==0 exit /b %R%
if exist "%DEST%\halo_core.dll" ren "%DEST%\halo_core.dll" %OLD%
ren "%DEST%\halo_core.next" halo_core.dll
set R=%ERRORLEVEL%
if not %R%==0 if exist "%DEST%\%OLD%" ren "%DEST%\%OLD%" halo_core.dll
exit /b %R%
