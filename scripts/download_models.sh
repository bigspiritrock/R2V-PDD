#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   download-h3-models              # Uses nvfp4_awq text encoder (recommended for RTX 4090 & 5090)
#   download-h3-models --te int8    # Optional: uses int8_convrot text encoder (27.14 GB) instead

TEXT_ENCODER_VARIANT="${TEXT_ENCODER_VARIANT:-nvfp4}"
MODELS_DIR="${MODELS_DIR:-${WORKSPACE_DIR:-/workspace}/ComfyUI/models}"
LOCK_FILE="/tmp/download_models.lock"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --te)
            TEXT_ENCODER_VARIANT="${2:-nvfp4}"
            shift 2
            ;;
        --dir)
            MODELS_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--te nvfp4|int8] [--dir /workspace/ComfyUI/models]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
    echo "[download] Another download_models.sh instance is already running (waiting)..."
    flock 9
fi

mkdir -p \
  "${MODELS_DIR}/diffusion_models" \
  "${MODELS_DIR}/text_encoders" \
  "${MODELS_DIR}/vae" \
  "${MODELS_DIR}/loras" \
  "${MODELS_DIR}/h3_adaln"

# Check free space on target volume (prevent running out of disk midway)
FREE_GB="$(df -BG --output=avail "${MODELS_DIR}" | tail -n1 | tr -dc '0-9')"
echo "[download] Target directory: ${MODELS_DIR} (${FREE_GB} GB available)"
if [ "${FREE_GB:-0}" -lt 5 ]; then
    echo "[ERROR] Less than 5 GB free on ${MODELS_DIR}. Attach/resize your RunPod Volume Disk." >&2
    exit 1
fi

download_file() {
    local url="$1"
    local dest="$2"
    local expected_sha256="${3:-}"
    local dir
    local file
    dir="$(dirname "${dest}")"
    file="$(basename "${dest}")"

    # Skip only if file exists, is non-empty, AND no incomplete .aria2 control file remains
    if [ -f "${dest}" ] && [ ! -f "${dest}.aria2" ] && [ -s "${dest}" ]; then
        echo "[skip] Already exists: ${dest}"
    else
        echo "[get] ${file} -> ${dir}/"
        if command -v aria2c >/dev/null 2>&1; then
            local header_args=()
            if [ -n "${HF_TOKEN:-}" ]; then
                header_args+=(--header="Authorization: Bearer ${HF_TOKEN}")
            fi
            aria2c \
                --allow-overwrite=false \
                --auto-file-renaming=false \
                --continue=true \
                --file-allocation=none \
                --max-connection-per-server=8 \
                --split=8 \
                --min-split-size=4M \
                --retry-wait=3 \
                --max-tries=10 \
                --console-log-level=warn \
                --summary-interval=15 \
                "${header_args[@]}" \
                -d "${dir}" \
                -o "${file}" \
                "${url}"
        else
            local curl_args=(-fL --retry 5 --retry-delay 3 -C -)
            if [ -n "${HF_TOKEN:-}" ]; then
                curl_args+=(-H "Authorization: Bearer ${HF_TOKEN}")
            fi
            curl "${curl_args[@]}" -o "${dest}" "${url}"
        fi
    fi

    if [ -n "${expected_sha256}" ]; then
        echo "[verify] Checking SHA256 for ${file}..."
        echo "${expected_sha256}  ${dest}" | sha256sum -c -
    fi
}

# 1. Diffusion model: H3 INT8 Pruned Ref2VA (~20.97 GB)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
  "${MODELS_DIR}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"

# 2. Text encoder: Qwen3-VL-32B
if [ "${TEXT_ENCODER_VARIANT}" = "int8" ]; then
    download_file \
      "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
      "${MODELS_DIR}/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
else
    download_file \
      "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
      "${MODELS_DIR}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
fi

# 3. FP16 Video VAE (~5.21 GB) & FP32 Audio VAE (~605 MB)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors" \
  "${MODELS_DIR}/vae/minimax_h3_video_vae_fp16.safetensors"

download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "${MODELS_DIR}/vae/minimax_h3_audio_vae_fp32.safetensors"

# 4. PDD 8-step Ref2VA LoRA (~1.66 GB) -> models/loras/ for ComfyUI-H3-PowerLoraStack
download_file \
  "https://huggingface.co/aptech0081/MiniMax-H3-PDD-ComfyUI/resolve/main/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors" \
  "${MODELS_DIR}/loras/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors" \
  "5531fa0da887c24ec0083b0050ea9e4ff03c479cfbe21ef586d1c5c79bdc78a1"

# 5. Small AdaLN basis safetensors (~5.26 MB) needed for dense PDD LoRA -> pruned base
GRID_BAKED="/opt/ComfyUI/custom_nodes/ComfyUI-H3-PowerLoraStack/h3_silu_temb_grid.safetensors"
GRID_DEST="${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors"
GRID_SHA="30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
if [ ! -f "${GRID_DEST}" ] && [ -f "${GRID_BAKED}" ]; then
    cp -f "${GRID_BAKED}" "${GRID_DEST}"
    echo "${GRID_SHA}  ${GRID_DEST}" | sha256sum -c -
else
    download_file \
      "https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/a7624b4c00626a8ae7e78860769389d706565190/h3_silu_temb_grid.safetensors" \
      "${GRID_DEST}" \
      "${GRID_SHA}"
fi

echo ""
echo "[done] All MiniMax H3 Ref2VA + PDD 8-step models downloaded to ${MODELS_DIR}."
echo "       Click Refresh (R) in ComfyUI (or run: comfyui-restart) to load new models."
