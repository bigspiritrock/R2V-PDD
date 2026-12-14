#!/usr/bin/env bash
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"

if pgrep -f "${COMFYUI_DIR}/main.py" >/dev/null 2>&1; then
  echo "Stopping running ComfyUI..."
  pkill -f "${COMFYUI_DIR}/main.py" || true
  for _ in $(seq 1 20); do
    if ! pgrep -f "${COMFYUI_DIR}/main.py" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
  if pgrep -f "${COMFYUI_DIR}/main.py" >/dev/null 2>&1; then
    pkill -9 -f "${COMFYUI_DIR}/main.py" || true
  fi
fi

/post_start.sh