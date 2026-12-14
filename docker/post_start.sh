#!/usr/bin/env bash
set -euo pipefail

COMFYUI_DIR="${COMFYUI_DIR:-/opt/ComfyUI}"
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
SEED_DIR="/opt/comfyui-seed"
LOG_DIR="${WORKSPACE_DIR}/logs"

echo "[post_start] Preparing workspace directories at ${WORKSPACE_DIR}..."
mkdir -p \
  "${WORKSPACE_DIR}/models/diffusion_models" \
  "${WORKSPACE_DIR}/models/text_encoders" \
  "${WORKSPACE_DIR}/models/vae" \
  "${WORKSPACE_DIR}/models/loras" \
  "${WORKSPACE_DIR}/models/h3_adaln" \
  "${WORKSPACE_DIR}/models/embeddings" \
  "${WORKSPACE_DIR}/models/controlnet" \
  "${WORKSPACE_DIR}/models/upscale_models" \
  "${WORKSPACE_DIR}/models/model_patches" \
  "${WORKSPACE_DIR}/input" \
  "${WORKSPACE_DIR}/output" \
  "${WORKSPACE_DIR}/user/default/workflows" \
  "${LOG_DIR}"

# Seed the small AdaLN grid safetensors required to rebase dense PDD LoRAs on pruned H3
if [[ ! -f "${WORKSPACE_DIR}/models/h3_adaln/h3_silu_temb_grid.safetensors" ]] && \
   [[ -f "${SEED_DIR}/models/h3_adaln/h3_silu_temb_grid.safetensors" ]]; then
  echo "[post_start] Seeding h3_silu_temb_grid.safetensors into ${WORKSPACE_DIR}/models/h3_adaln/..."
  cp "${SEED_DIR}/models/h3_adaln/h3_silu_temb_grid.safetensors" \
     "${WORKSPACE_DIR}/models/h3_adaln/h3_silu_temb_grid.safetensors"
fi

# Seed any user workflows from the Docker image without overwriting edited ones on volume
if [[ -d "${SEED_DIR}/workflows" ]]; then
  while IFS= read -r -d '' wf; do
    wf_name="$(basename "$wf")"
    if [[ ! -f "${WORKSPACE_DIR}/user/default/workflows/${wf_name}" ]]; then
      echo "[post_start] Installing workflow ${wf_name}..."
      cp "$wf" "${WORKSPACE_DIR}/user/default/workflows/${wf_name}"
    fi
  done < <(find "${SEED_DIR}/workflows" -maxdepth 1 -type f -name '*.json' -print0)
fi

# Ensure ComfyUI starts in Light Mode
SETTINGS_FILE="${WORKSPACE_DIR}/user/default/comfy.settings.json"
python3 - "$SETTINGS_FILE" "${SEED_DIR}/comfy.settings.json" <<'PYEOF'
import json
import os
import sys

dst, default_src = sys.argv[1], sys.argv[2]
data = {}
if os.path.isfile(dst):
    try:
        with open(dst, "r", encoding="utf-8") as f:
            loaded = json.load(f)
            if isinstance(loaded, dict):
                data = loaded
    except Exception:
        data = {}

if not data and os.path.isfile(default_src):
    with open(default_src, "r", encoding="utf-8") as f:
        data = json.load(f)

data["Comfy.ColorPalette"] = "light"
data.setdefault("Comfy.UseNewMenu", "Top")
data.setdefault("Comfy.TutorialCompleted", True)

os.makedirs(os.path.dirname(dst), exist_ok=True)
with open(dst, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PYEOF

# Symlink ComfyUI directories to the persistent volume disk without losing image defaults
for dir in models input output user; do
  target="${WORKSPACE_DIR}/${dir}"
  link_path="${COMFYUI_DIR}/${dir}"
  if [[ -e "$link_path" && ! -L "$link_path" ]]; then
    cp -rn "${link_path}/." "${target}/" 2>/dev/null || true
    rm -rf "$link_path"
  fi
  ln -sfn "$target" "$link_path"
done

# Create comfyui_args.txt template if absent
ARGS_FILE="${WORKSPACE_DIR}/comfyui_args.txt"
if [[ ! -f "$ARGS_FILE" ]]; then
  cat <<'EOF' > "$ARGS_FILE"
# Optional extra ComfyUI CLI arguments (one flag or flag+value per line).
# Examples:
# --enable-triton-backend
# --fast fp16_accumulation
# --preview-method auto
EOF
fi

# Optional auto-download of models on boot if AUTO_DOWNLOAD_MODELS=true
if [[ "${AUTO_DOWNLOAD_MODELS:-false}" == "true" ]]; then
  echo "[post_start] AUTO_DOWNLOAD_MODELS=true -> downloading models to ${WORKSPACE_DIR}..."
  /usr/local/bin/download_models.sh "${WORKSPACE_DIR}" >> "${LOG_DIR}/download_models.log" 2>&1
fi

# Collect extra CLI arguments safely
EXTRA_ARGS=()
while IFS= read -r line || [[ -n "$line" ]]; do
  line="${line%%#*}"
  line="$(echo "$line" | xargs)"
  if [[ -n "$line" ]]; then
    read -ra tokens <<< "$line"
    EXTRA_ARGS+=("${tokens[@]}")
  fi
done < "$ARGS_FILE"

# Start ComfyUI automatically in the background (so /start.sh continues to sleep infinity)
if pgrep -f "${COMFYUI_DIR}/main.py" >/dev/null 2>&1; then
  echo "[post_start] ComfyUI is already running."
else
  echo "[post_start] Starting ComfyUI on 0.0.0.0:8188 (Light Mode)..."
  cd "${COMFYUI_DIR}"
  setsid python3 "${COMFYUI_DIR}/main.py" \
    --listen 0.0.0.0 \
    --port 8188 \
    --enable-manager \
    "${EXTRA_ARGS[@]}" \
    > "${LOG_DIR}/comfyui.log" 2>&1 < /dev/null &
  echo "[post_start] ComfyUI started (PID $!). Logs: ${LOG_DIR}/comfyui.log"
fi