#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="/opt/ComfyUI"
WS_COMFY="${WORKSPACE_DIR:-/workspace}/ComfyUI"

echo "[init] Preparing workspace directories under ${WS_COMFY}..."

mkdir -p \
  "${WS_COMFY}/models/diffusion_models" \
  "${WS_COMFY}/models/text_encoders" \
  "${WS_COMFY}/models/vae" \
  "${WS_COMFY}/models/loras" \
  "${WS_COMFY}/models/h3_adaln" \
  "${WS_COMFY}/models/checkpoints" \
  "${WS_COMFY}/models/controlnet" \
  "${WS_COMFY}/models/upscale_models" \
  "${WS_COMFY}/models/latent_upscale_models" \
  "${WS_COMFY}/models/clip_vision" \
  "${WS_COMFY}/models/vae_approx" \
  "${WS_COMFY}/input" \
  "${WS_COMFY}/output" \
  "${WS_COMFY}/user/default/workflows" \
  "${WS_COMFY}/logs"

# Safely symlink ComfyUI mutable directories to /workspace/ComfyUI
for sub in models input output user; do
    dst="${COMFY_DIR}/${sub}"
    src="${WS_COMFY}/${sub}"
    if [ -L "${dst}" ]; then
        current_target="$(readlink -f "${dst}" || true)"
        if [ "${current_target}" != "$(readlink -f "${src}")" ]; then
            rm -f "${dst}"
            ln -sfn "${src}" "${dst}"
        fi
    else
        if [ -d "${dst}" ]; then
            cp -rn "${dst}/." "${src}/" 2>/dev/null || true
            rm -rf "${dst}"
        fi
        ln -sfn "${src}" "${dst}"
    fi
done

# Mirror the small AdaLN grid safetensors onto volume models/h3_adaln if not already there
GRID_SRC="${COMFY_DIR}/custom_nodes/ComfyUI-H3-PowerLoraStack/h3_silu_temb_grid.safetensors"
GRID_DST="${WS_COMFY}/models/h3_adaln/h3_silu_temb_grid.safetensors"
if [ -f "${GRID_SRC}" ] && [ ! -f "${GRID_DST}" ]; then
    cp -f "${GRID_SRC}" "${GRID_DST}"
fi

# Copy user workflow JSONs (non-clobbering unless FORCE_SYNC_WORKFLOWS=true)
if [ -d /opt/workflows ]; then
    shopt -s nullglob
    for wf in /opt/workflows/*.json; do
        base="$(basename "${wf}")"
        if [ "${FORCE_SYNC_WORKFLOWS:-false}" = "true" ] || [ ! -f "${WS_COMFY}/user/default/workflows/${base}" ]; then
            cp -f "${wf}" "${WS_COMFY}/user/default/workflows/${base}"
            echo "[init] Installed workflow: ${base}"
        fi
    done
    shopt -u nullglob
fi

# Ensure ComfyUI starts in Light Mode while preserving any other existing user settings
SETTINGS_FILE="${WS_COMFY}/user/default/comfy.settings.json"
/opt/venv/bin/python - "${SETTINGS_FILE}" <<'PY'
import json, os, sys

path = sys.argv[1]
data = {}
if os.path.exists(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
    except Exception:
        data = {}

data["Comfy.ColorPalette"] = "light"
data.setdefault("Comfy.TutorialCompleted", True)

tmp = f"{path}.tmp"
with open(tmp, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
os.replace(tmp, path)
PY

echo "[init] Workspace ready (Light Mode enabled)."
