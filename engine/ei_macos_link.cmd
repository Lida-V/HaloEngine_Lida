@echo off
"%~dp0..\work\EI15\tools\ziglang\zig.exe" cc -target aarch64-macos.11.0 %*
