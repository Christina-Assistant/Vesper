@echo off
setlocal
cd /d "%~dp0" || goto failed

where cargo >nul 2>nul
if errorlevel 1 (
    echo Error: cargo is not on PATH.
    goto failed
)

if not defined VESPER_BIND set "VESPER_BIND=127.0.0.1:8000"
echo Starting Vesper API at http://%VESPER_BIND%
cargo run --locked --bin vesper-api
set "exit_code=%ERRORLEVEL%"
echo.
echo Vesper API exited with code %exit_code%.
pause
exit /b %exit_code%

:failed
echo.
pause
exit /b 1
