#!/usr/bin/env bash
set -euo pipefail
/opt/scripts/stop_comfyui.sh
/opt/scripts/init_workspace.sh
/opt/scripts/start_comfyui.sh
