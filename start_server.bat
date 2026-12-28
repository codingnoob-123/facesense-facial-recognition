@echo off
setlocal
title FaceSense Autonomous Server [PERMANENT]
echo [FaceSense] Starting permanent self-healing server watchdog...
echo [FaceSense] Close this window ONLY if you want to stop the server.
echo.

set PYTHON=c:\Users\harsh\OneDrive\Desktop\idp\venv\Scripts\python.exe
set SCRIPT=c:\Users\harsh\OneDrive\Desktop\idp\server.py
set WORKDIR=c:\Users\harsh\OneDrive\Desktop\idp

:LOOP
echo [%DATE% %TIME%] Launching FaceSense server...
cd /d "%WORKDIR%"
"%PYTHON%" -X utf8 "%SCRIPT%"
echo [%DATE% %TIME%] Server exited (code %ERRORLEVEL%). Restarting in 3 seconds...
timeout /t 3 /nobreak >nul
goto LOOP
