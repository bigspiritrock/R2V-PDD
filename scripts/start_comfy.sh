#!/usr/bin/env bash
set -euo pipefail

# 1. Start base RunPod services (nginx, sshd, jupyterlab, env export)
/start.sh &
RUNPOD_START_PID=$!

# Give /start.sh a moment to mount/prepare services & /etc/rp_environment
sleep 2

WORKSPACE="${RP_WORKSPACE:-/workspace}"
COMFY_DIR="/opt/ComfyUI"

# Auto-detect existing /workspace/ComfyUI/models to avoid duplicating models on an existing volume
if [[ -n "${MODELS_DIR:-}" ]]; then
    TARGET_MODELS="${MODELS_DIR}"
elif [[ -d "${WORKSPACE}/ComfyUI/models" && ! -d "${WORKSPACE}/models" ]]; then
    TARGET_MODELS="${WORKSPACE}/ComfyUI/models"
else
    TARGET_MODELS="${WORKSPACE}/models"
fi

TARGET_INPUT="${WORKSPACE}/input"
TARGET_OUTPUT="${WORKSPACE}/output"
TARGET_USER="${WORKSPACE}/user"
TARGET_LOGS="${WORKSPACE}/logs"

mkdir -p \
    "${TARGET_MODELS}/diffusion_models" \
    "${TARGET_MODELS}/text_encoders" \
    "${TARGET_MODELS}/vae" \
    "${TARGET_MODELS}/loras" \
    "${TARGET_MODELS}/h3_adaln" \
    "${TARGET_MODELS}/embeddings" \
    "${TARGET_MODELS}/checkpoints" \
    "${TARGET_MODELS}/upscale_models" \
    "${TARGET_MODELS}/latent_upscale_models" \
    "${TARGET_MODELS}/model_patches" \
    "${TARGET_INPUT}" \
    "${TARGET_OUTPUT}" \
    "${TARGET_USER}/default/workflows" \
    "${TARGET_LOGS}" \
    "${WORKSPACE}/.cache/triton" \
    "${WORKSPACE}/.cache/torchinductor"

# Persist Triton & TorchInductor caches on volume disk
export TRITON_CACHE_DIR="${WORKSPACE}/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORKSPACE}/.cache/torchinductor"

# Symlink ComfyUI storage folders onto the volume disk
link_dir() {
    local src="$1"
    local dst="$2"
    if [[ -L "${src}" ]]; then
        ln -sfn "${dst}" "${src}"
    elif [[ -d "${src}" ]]; then
        cp -rn "${src}/." "${dst}/" 2>/dev/null || true
        rm -rf "${src}"
        ln -s "${dst}" "${src}"
    else
        ln -s "${dst}" "${src}"
    fi
}

link_dir "${COMFY_DIR}/models" "${TARGET_MODELS}"
link_dir "${COMFY_DIR}/input" "${TARGET_INPUT}"
link_dir "${COMFY_DIR}/output" "${TARGET_OUTPUT}"
link_dir "${COMFY_DIR}/user" "${TARGET_USER}"

# Seed the 5.26 MB AdaLN grid file onto the volume if not already present
if [[ -f /opt/h3_adaln/h3_silu_temb_grid.safetensors && ! -f "${TARGET_MODELS}/h3_adaln/h3_silu_temb_grid.safetensors" ]]; then
    cp /opt/h3_adaln/h3_silu_temb_grid.safetensors "${TARGET_MODELS}/h3_adaln/h3_silu_temb_grid.safetensors"
fi

# Copy baked workflows from repo into ComfyUI's user workflows directory
if [[ -d /opt/workflows ]]; then
    for wf in /opt/workflows/*.json; do
        [[ -e "$wf" ]] || continue
        cp -u "$wf" "${TARGET_USER}/default/workflows/$(basename "$wf")"
    done
fi

# Keep helper script accessible on /workspace too
cp -u /opt/scripts/download_models.sh "${WORKSPACE}/download_models.sh"
chmod +x "${WORKSPACE}/download_models.sh"

# Enforce light mode in comfy.settings.json while preserving any existing user settings
SETTINGS_FILE="${TARGET_USER}/default/comfy.settings.json"
python3 - <<PY
import json, pathlib

settings_path = pathlib.Path("${SETTINGS_FILE}")
default_path = pathlib.Path("/opt/config/comfy.settings.json")

data = {}
if settings_path.exists():
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}

defaults = json.loads(default_path.read_text(encoding="utf-8"))
for k, v in defaults.items():
    data.setdefault(k, v)

data["Comfy.ColorPalette"] = "light"

settings_path.parent.mkdir(parents=True, exist_ok=True)
settings_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

# 2. Automatically download missing models onto the volume disk on Pod startup
AUTO_DOWNLOAD_MODELS="${AUTO_DOWNLOAD_MODELS:-true}"
AUTO_DOWNLOAD_MODE="${AUTO_DOWNLOAD_MODE:-sync}"

if [[ "${AUTO_DOWNLOAD_MODELS}" == "true" ]]; then
    DOWNLOAD_ARGS=()
    if [[ "${H3_USE_INT8_TE:-false}" == "true" ]]; then
        DOWNLOAD_ARGS+=(--int8-te)
    fi

    if [[ "${AUTO_DOWNLOAD_MODE}" == "background" ]]; then
        echo "[start_comfy] Starting background model download (logs: ${TARGET_LOGS}/model_download.log)..."
        /opt/scripts/download_models.sh "${DOWNLOAD_ARGS[@]}" > "${TARGET_LOGS}/model_download.log" 2>&1 &
    else
        echo "[start_comfy] Checking / auto-downloading models onto volume disk before starting ComfyUI..."
        if ! /opt/scripts/download_models.sh "${DOWNLOAD_ARGS[@]}" 2>&1 | tee -a "${TARGET_LOGS}/model_download.log"; then
            echo "[start_comfy] WARNING: Model auto-download failed. Check ${TARGET_LOGS}/model_download.log (Pod SSH/Jupyter/ComfyUI will still start)."
        fi
    fi
else
    echo "[start_comfy] AUTO_DOWNLOAD_MODELS=false; skipping automatic model download."
fi

# 3. Ensure PyTorch's bundled CUDA 13 libs come first and strip /usr/local/cuda*/lib64 from LD_LIBRARY_PATH
PIP_NVIDIA_LIBS="$(python3 -c "import glob; print(':'.join(sorted(glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib'))))")"
CLEAN_LD="$(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -Ev '^/usr/local/cuda(-[0-9.]+)?(/targets/[^/]+)?/lib(64)?$' | grep -v '/dist-packages/nvidia/' | paste -sd: - || true)"
export LD_LIBRARY_PATH="${PIP_NVIDIA_LIBS}${CLEAN_LD:+:${CLEAN_LD}}"

# Quick cuBLASLt sanity check logged on boot
python3 - <<'PY' || true
import torch
print("[cublas_check] PyTorch:", torch.__version__, "Device:", torch.cuda.get_device_name(0))
for dt in (torch.float16, torch.float32):
    u = torch.randn((14, 4096), device="cuda:0", dtype=dt)
    v = torch.randn((4096, 4096), device="cuda:0", dtype=dt)
    _ = torch.nn.functional.linear(u, v)
torch.cuda.synchronize()
with open("/proc/self/maps", encoding="utf-8") as f:
    libs = sorted({line.split()[-1] for line in f if any(k in line for k in ("libcublas", "libnvJitLink"))})
print("[cublas_check] OK | Loaded:", libs)
PY

# 4. Launch ComfyUI in a restart-friendly background loop (supports ComfyUI-Manager "Restart")
start_comfyui_loop() {
    cd "${COMFY_DIR}"
    local extra_args="${COMFYUI_EXTRA_ARGS:-}"
    while true; do
        echo "[start_comfy] Launching ComfyUI v0.46.0 on 0.0.0.0:8188 (Light Mode)..."
        # shellcheck disable=SC2086
        python3 -u main.py \
            --listen 0.0.0.0 \
            --port 8188 \
            --enable-manager \
            --preview-method auto \
            ${extra_args} 2>&1 | tee -a "${TARGET_LOGS}/comfyui.log" || true
        echo "[start_comfy] ComfyUI exited; restarting in 2 seconds..."
        sleep 2
    done
}

start_comfyui_loop &

# Keep container alive tied to /start.sh
wait "${RUNPOD_START_PID}"
