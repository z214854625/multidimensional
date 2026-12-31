#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

echo "========================================"
echo " Stock Quant App - Streamlit Launcher"
echo "========================================"
echo

echo "[1/2] Installing dependencies (skip if up-to-date)..."
pip install -q -r requirements.txt

echo
echo "[2/2] Starting Streamlit..."
echo " - URL: http://localhost:8501"
echo " - Press Ctrl+C in this window to stop."
echo

# Try to open browser after 5s (Linux: xdg-open, macOS: open)
(
    sleep 5
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open http://localhost:8501 >/dev/null 2>&1 || true
    elif command -v open >/dev/null 2>&1; then
        open http://localhost:8501 >/dev/null 2>&1 || true
    fi
) &

# Headless mode skips first-run email prompt
streamlit run app.py --server.headless true --server.port 8501

echo
echo "Streamlit stopped."
