#!/usr/bin/env bash
set -euo pipefail

PID_FILE="/tmp/comfyui.pid"
if [ -f "${PID_FILE}" ]; then
    PID="$(cat "${PID_FILE}")"
    if kill -0 "${PID}" 2>/dev/null; then
        echo "[comfyui] Stopping PID ${PID}..."
        kill "${PID}"
        for _ in $(seq 1 20); do
            kill -0 "${PID}" 2>/dev/null || break
            sleep 0.5
        done
        kill -9 "${PID}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
fi
pkill -f "/opt/ComfyUI/main.py" 2>/dev/null || true
echo "[comfyui] Stopped."
