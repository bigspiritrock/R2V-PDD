#!/usr/bin/env bash
set -euo pipefail

if [[ -d /opt/venv/bin ]]; then
    export PATH="/opt/venv/bin:${PATH}"
fi

# Auto-detect ComfyUI models directory (or override with MODELS_DIR=/path/to/models)
if [[ -z "${MODELS_DIR:-}" ]]; then
    if [[ -d /workspace/models ]]; then
        MODELS_DIR="/workspace/models"
    elif [[ -d /workspace/runpod-slim/ComfyUI/models ]]; then
        MODELS_DIR="/workspace/runpod-slim/ComfyUI/models"
    elif [[ -d /workspace/ComfyUI/models ]]; then
        MODELS_DIR="/workspace/ComfyUI/models"
    else
        MODELS_DIR="/opt/ComfyUI/models"
    fi
fi

# Options:
#   VIDEO_VAE_VARIANT=both|fp16|int8   (default: both -> guarantees compatibility with any workflow)
#   TEXT_ENCODER_VARIANT=nvfp4|int8    (default: nvfp4 -> works on both RTX 4090 and RTX 5090)
#   HF_TOKEN=hf_...                    (optional, if Hugging Face requires auth or rate-limits)
VIDEO_VAE_VARIANT="${VIDEO_VAE_VARIANT:-both}"
TEXT_ENCODER_VARIANT="${TEXT_ENCODER_VARIANT:-nvfp4}"

echo "============================================================"
echo " MiniMax-H3 Ref2VA (INT8 Pruned + 8-Step PDD) Downloader"
echo " Target MODELS_DIR: ${MODELS_DIR}"
echo "============================================================"

mkdir -p \
    "${MODELS_DIR}/diffusion_models" \
    "${MODELS_DIR}/text_encoders" \
    "${MODELS_DIR}/vae" \
    "${MODELS_DIR}/loras" \
    "${MODELS_DIR}/h3_adaln"

# Ensure hf CLI + hf_xet are available (helpful if running standalone on another pod)
if ! command -v hf >/dev/null 2>&1; then
    echo "Installing huggingface_hub[hf_xet]..."
    pip install -U "huggingface_hub[hf_xet]>=1.0.0"
fi

export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"

download_hf_file() {
    local repo="$1"
    local repo_path="$2"
    local dest_file="$3"
    local tmp_dir

    if [[ -s "${dest_file}" ]]; then
        echo "[SKIP] Already exists: ${dest_file}"
        return 0
    fi

    echo "[DOWN] ${repo} :: ${repo_path} -> ${dest_file}"
    tmp_dir="$(mktemp -d "${MODELS_DIR}/.hf_dl_XXXXXX")"
    trap 'rm -rf "${tmp_dir}"' RETURN

    hf download "${repo}" "${repo_path}" --local-dir "${tmp_dir}"
    mkdir -p "$(dirname "${dest_file}")"
    mv -f "${tmp_dir}/${repo_path}" "${dest_file}"
    rm -rf "${tmp_dir}"
    trap - RETURN
}

# 1. H3 Ref2VA Pruned INT8 ConvRot Diffusion Model (~21.0 GB)
download_hf_file \
    "Comfy-Org/MiniMax-H3" \
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
    "${MODELS_DIR}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"

# 2. 8-Step PDD Acceleration LoRA for Ref2VA (~1.66 GB) -> placed in models/loras for ComfyUI-H3-PowerLoraStack
download_hf_file \
    "aptech0081/MiniMax-H3-PDD-ComfyUI" \
    "minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors" \
    "${MODELS_DIR}/loras/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors"

# 3. AdaLN SiLU Timestep Grid (~5.5 MB) for dense->curve AdaLN rebasing in H3 PowerLoraStack
if [[ ! -s "${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors" ]]; then
    echo "[DOWN] h3_silu_temb_grid.safetensors -> ${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors"
    if ! download_hf_file \
        "deAPI-ai/minimax-h3-33b-int8" \
        "loras/h3_silu_temb_grid.safetensors" \
        "${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors"; then
        curl -fSL --retry 3 \
            -o "${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors" \
            "https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/main/h3_silu_temb_grid.safetensors"
    fi
else
    echo "[SKIP] Already exists: ${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors"
fi

# 4. Qwen3-VL-32B Text Encoder
if [[ "${TEXT_ENCODER_VARIANT}" == "int8" ]]; then
    download_hf_file \
        "Comfy-Org/MiniMax-H3" \
        "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
        "${MODELS_DIR}/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
else
    download_hf_file \
        "Comfy-Org/MiniMax-H3" \
        "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
        "${MODELS_DIR}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
fi

# 5. Video VAE(s)
if [[ "${VIDEO_VAE_VARIANT}" == "fp16" || "${VIDEO_VAE_VARIANT}" == "both" ]]; then
    download_hf_file \
        "Comfy-Org/MiniMax-H3" \
        "vae/minimax_h3_video_vae_fp16.safetensors" \
        "${MODELS_DIR}/vae/minimax_h3_video_vae_fp16.safetensors"
fi
if [[ "${VIDEO_VAE_VARIANT}" == "int8" || "${VIDEO_VAE_VARIANT}" == "both" ]]; then
    download_hf_file \
        "Comfy-Org/MiniMax-H3" \
        "vae/minimax_h3_video_vae_int8_convrot.safetensors" \
        "${MODELS_DIR}/vae/minimax_h3_video_vae_int8_convrot.safetensors"
fi

# 6. Audio VAE (~0.61 GB)
download_hf_file \
    "Comfy-Org/MiniMax-H3" \
    "vae/minimax_h3_audio_vae_fp32.safetensors" \
    "${MODELS_DIR}/vae/minimax_h3_audio_vae_fp32.safetensors"

echo "============================================================"
echo " Done! Downloaded files:"
ls -lh \
    "${MODELS_DIR}/diffusion_models/" \
    "${MODELS_DIR}/loras/" \
    "${MODELS_DIR}/h3_adaln/" \
    "${MODELS_DIR}/text_encoders/" \
    "${MODELS_DIR}/vae/"
echo "============================================================"
