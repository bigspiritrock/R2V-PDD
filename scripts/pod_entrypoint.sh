#!/usr/bin/env bash
set -euo pipefail

/opt/scripts/init_workspace.sh
/opt/scripts/start_comfyui.sh

# Optional: set AUTO_DOWNLOAD_MODELS=true in RunPod Template Env Vars to fetch models automatically on boot
if [ "${AUTO_DOWNLOAD_MODELS:-false}" = "true" ]; then
    echo "[entrypoint] AUTO_DOWNLOAD_MODELS=true -> starting model download in background..."
    nohup /opt/scripts/download_models.sh >> "${WORKSPACE_DIR:-/workspace}/ComfyUI/logs/download_models.log" 2>&1 &
fi

if [ -x /start.sh ]; then
    exec /start.sh
else
    echo "[entrypoint] /start.sh not found; keeping container alive..."
    exec sleep infinity
fi
