@echo off
setlocal
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VS=%%i
if not defined VS exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set DIR=%~dp0..\work\lighting\trace
if not exist "%DIR%" mkdir "%DIR%"
pushd "%DIR%"
dxc -T cs_6_5 -E main -O3 -Fo rays.dxil "%~dp0trace.hlsl" || exit /b 1
cl /nologo /std:c++17 /O2 /EHsc /LD /utf-8 "%~dp0halo_trace.cpp" d3d12.lib dxgi.lib /link /OUT:halo_trace.dll
set R=%errorlevel%
popd
exit /b %R%
