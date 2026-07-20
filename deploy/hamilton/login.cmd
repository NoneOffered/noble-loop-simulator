@echo off
title Noble Loop - Hamilton login v3
cd /d "%~dp0"
echo Launching login.ps1 v3 ...
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0login.ps1"
echo.
echo Exit code: %ERRORLEVEL%
pause
