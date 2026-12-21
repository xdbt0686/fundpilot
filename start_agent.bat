@echo off
setlocal
title FundPilot Launcher

rem Dynamically locate repository directory (no hardcoded drive/path)
set "DIR=%~dp0"
if "%DIR:~-1%"=="\" set "DIR=%DIR:~0,-1%"

if defined OLLAMA_MODEL (
    set "MODEL=%OLLAMA_MODEL%"
) else (
    set "MODEL=qwen2.5:14b"
)

if exist "%DIR%\.venv\Scripts\python.exe" (
    set "PY=%DIR%\.venv\Scripts\python.exe"
) else (
    set "PY=python"
)

cd /d "%DIR%" || (
    echo ERROR: Cannot enter project directory: %DIR%
    pause
    exit /b 1
)

echo Project : %DIR%
echo Python  : %PY%
echo Model   : %MODEL%
echo.

powershell -NoProfile -Command "try{Invoke-WebRequest http://localhost:11434/ -UseBasicParsing -TimeoutSec 2 | Out-Null; exit 0}catch{exit 1}" >nul 2>&1
if errorlevel 1 (
    echo [WARN] Ollama does not appear to be running on http://localhost:11434
    echo        Start Ollama in another window with: ollama serve
    echo.
) else (
    echo Ollama  : running
    echo.
)

echo Select mode:
echo   1  Dashboard + Monitor loop
echo   2  Agent chat  [3-layer AI]
echo   3  Buy recommendations
echo   4  Dashboard only
echo   5  Monitor loop only
echo   6  Overlap analysis
echo   7  Portfolio analysis
echo   8  Train PyTorch intent classifier
echo.
set /p "M=Enter number (1-8): "

if "%M%"=="1" goto FULL
if "%M%"=="2" goto AGENT
if "%M%"=="3" goto RECOMMEND
if "%M%"=="4" goto DASH
if "%M%"=="5" goto LOOP
if "%M%"=="6" goto OVERLAP
if "%M%"=="7" goto PORTFOLIO
if "%M%"=="8" goto TRAIN
echo Invalid choice.
pause
exit /b 1

:FULL
start "FundPilot Monitor" cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" run_monitor_loop.py"
start "FundPilot Dashboard" cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" web_main.py"
echo Started. This window can be closed.
pause
exit /b 0

:AGENT
cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" main.py agent"
exit /b 0

:RECOMMEND
cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" main.py recommend"
exit /b 0

:DASH
start "FundPilot Dashboard" cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" web_main.py"
echo Started. This window can be closed.
pause
exit /b 0

:LOOP
cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" run_monitor_loop.py"
exit /b 0

:OVERLAP
cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" main.py overlap"
exit /b 0

:PORTFOLIO
cmd /k "cd /d "%DIR%" && set OLLAMA_MODEL=%MODEL% && "%PY%" main.py portfolio"
exit /b 0

:TRAIN
cmd /k "cd /d "%DIR%" && "%PY%" main.py train-intent"
exit /b 0
