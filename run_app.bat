@echo off
title TrafficVision AI Desktop Application
cd /d "%~dp0"
echo Starting TrafficVision AI...
python main.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo TrafficVision AI encountered an error. Press any key to exit.
    pause
)
