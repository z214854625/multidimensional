#!/usr/bin/env bash

PORT=8501

echo "========================================"
echo " Stock Quant App - Stop Streamlit"
echo "========================================"
echo

# lsof 优先（Linux/macOS 原生）
PIDS=$(lsof -ti tcp:"$PORT" 2>/dev/null || true)

# 若没有 lsof，尝试 ss / netstat
if [ -z "$PIDS" ]; then
    PIDS=$(ss -ltnp 2>/dev/null | grep ":$PORT " | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u || true)
fi
if [ -z "$PIDS" ]; then
    PIDS=$(netstat -ano 2>/dev/null | grep ":$PORT " | grep LISTENING | awk '{print $NF}' | sort -u || true)
fi

if [ -z "$PIDS" ]; then
    echo "[stop] No process listening on port $PORT. Already stopped."
    exit 0
fi

echo "[stop] Killing PIDs: $PIDS"
for pid in $PIDS; do
    kill "$pid" 2>/dev/null || true
done

sleep 1

# 仍存活的强杀
REMAINING=$(lsof -ti tcp:"$PORT" 2>/dev/null || true)
if [ -n "$REMAINING" ]; then
    echo "[stop] Force killing: $REMAINING"
    for pid in $REMAINING; do
        kill -9 "$pid" 2>/dev/null || true
    done
fi

echo "[stop] Streamlit stopped."
