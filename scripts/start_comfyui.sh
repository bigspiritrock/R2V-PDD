#!/usr/bin/env bash
set -euo pipefail

PID_FILE="/tmp/comfyui.pid"
LOG_FILE="${WORKSPACE_DIR:-/workspace}/ComfyUI/logs/comfyui.log"

if [ -f "${PID_FILE}" ] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
    echo "[comfyui] Already running (PID $(cat "${PID_FILE}"))."
    exit 0
fi

mkdir -p "$(dirname "${LOG_FILE}")"

ARGS=(
  --listen "${COMFYUI_LISTEN:-0.0.0.0}"
  --port "${COMFYUI_PORT:-8188}"
  --enable-manager
)

# Optional persistent args file on volume (/workspace/ComfyUI/comfyui_args.txt)
ARGS_FILE="${WORKSPACE_DIR:-/workspace}/ComfyUI/comfyui_args.txt"
if [ -f "${ARGS_FILE}" ]; then
    while IFS= read -r line || [ -n "${line}" ]; do
        line="${line%%#*}"
        line="$(echo "${line}" | xargs)"
        if [ -n "${line}" ]; then
            # shellcheck disable=SC2206
            ARGS+=(${line})
        fi
    done < "${ARGS_FILE}"
fi

# Optional env var args (e.g., --fast-disk)
if [ -n "${COMFYUI_EXTRA_ARGS:-}" ]; then
    # shellcheck disable=SC2206
    ARGS+=(${COMFYUI_EXTRA_ARGS})
fi

echo "[comfyui] Starting ComfyUI on port ${COMFYUI_PORT:-8188}..."
cd /opt/ComfyUI
nohup /opt/venv/bin/python -u /opt/ComfyUI/main.py "${ARGS[@]}" >> "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"
echo "[comfyui] Started in background (PID $(cat "${PID_FILE}"), logs: ${LOG_FILE})."
