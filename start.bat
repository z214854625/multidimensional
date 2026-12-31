@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ========================================
echo  Stock Quant App - Streamlit Launcher
echo ========================================
echo

echo [1/2] Installing dependencies (skip if up-to-date)...
pip install -q -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed. Please check Python environment.
    pause
    exit /b 1
)

echo.
echo [2/2] Starting Streamlit...
echo  - URL: http://localhost:8501
echo  - Browser opens in 5 seconds automatically.
echo  - Press Ctrl+C in this window to stop.
echo.

REM Open browser after 5s (background, non-blocking)
start /b cmd /c "timeout /t 5 /nobreak >nul & start http://localhost:8501"

REM Headless mode skips first-run email prompt
streamlit run app.py --server.headless true --server.port 8501

echo.
echo Streamlit stopped. Press any key to close this window.
pause >nul
