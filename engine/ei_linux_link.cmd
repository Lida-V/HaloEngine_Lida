@echo off
"%~dp0..\work\EI15\tools\ziglang\zig.exe" cc -target x86_64-linux-gnu.2.28 %*
