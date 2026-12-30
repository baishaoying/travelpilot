@echo off
REM One-click launcher for TravelPilot (pure ASCII to avoid console encoding issues).
cd /d "%~dp0"

set "LAUNCHER=scripts\launch_app.py"
set "PYEXE=.venv\Scripts\python.exe"

if exist "%PYEXE%" (
    "%PYEXE%" "%LAUNCHER%" %*
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 "%LAUNCHER%" %*
    ) else (
        python "%LAUNCHER%" %*
    )
)

if errorlevel 1 (
    echo.
    echo Launcher exited with an error. See messages above.
    pause
)
