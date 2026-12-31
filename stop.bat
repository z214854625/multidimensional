@echo off
chcp 65001 >nul

set PORT=8501
set FOUND=0

echo ========================================
echo  Stock Quant App - Stop Streamlit
echo ========================================
echo

for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%PORT% " ^| findstr "LISTENING"') do (
    echo [stop] Killing PID %%a on port %PORT%
    taskkill /F /PID %%a >nul 2>&1
    set FOUND=1
)

if "%FOUND%"=="0" (
    echo [stop] No process listening on port %PORT%. Already stopped.
) else (
    echo [stop] Streamlit stopped.
)

timeout /t 2 /nobreak >nul
