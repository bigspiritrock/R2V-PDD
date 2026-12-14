#!/usr/bin/env bash
set -euo pipefail

VERIFY_SHA256=false
WORKSPACE_ARG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --verify)
      VERIFY_SHA256=true
      shift
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--verify] [WORKSPACE_DIR]"
      echo "  --verify       Run full sha256sum verification on every file (~44 GB)"
      echo "  WORKSPACE_DIR  Target volume mount (default: \${WORKSPACE_DIR:-/workspace})"
      exit 0
      ;;
    *)
      WORKSPACE_ARG="$1"
      shift
      ;;
  esac
done

TARGET_ROOT="${WORKSPACE_ARG:-${WORKSPACE_DIR:-/workspace}}"
MODELS_DIR="${TARGET_ROOT}/models"

if [[ ! -d "$TARGET_ROOT" ]]; then
  echo "Error: Target volume directory '$TARGET_ROOT' does not exist." >&2
  exit 1
fi

mkdir -p \
  "${MODELS_DIR}/diffusion_models" \
  "${MODELS_DIR}/text_encoders" \
  "${MODELS_DIR}/vae" \
  "${MODELS_DIR}/loras" \
  "${MODELS_DIR}/h3_adaln"

# Check free disk space (~44.2 GB required)
FREE_KB=$(df -Pk "$MODELS_DIR" | awk 'NR==2 {print $4}')
FREE_GB=$(( FREE_KB / 1024 / 1024 ))
echo "Target models directory: ${MODELS_DIR} (~${FREE_GB} GB free)"
if (( FREE_GB < 46 )); then
  echo "WARNING: Less than 46 GB free on ${MODELS_DIR}. All 6 files require ~44.2 GB total." >&2
fi

validate_safetensors() {
  local file="$1"
  local min_bytes="$2"
  python3 - "$file" "$min_bytes" <<'PYEOF'
import json
import os
import struct
import sys

path, min_bytes = sys.argv[1], int(sys.argv[2])
if not os.path.isfile(path):
    sys.exit(1)
size = os.path.getsize(path)
if size < min_bytes:
    print(f"File too small ({size} < {min_bytes}): {path}", file=sys.stderr)
    sys.exit(1)
with open(path, "rb") as f:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        sys.exit(1)
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0 or header_len > 100_000_000 or header_len + 8 > size:
        print(f"Invalid safetensors header length ({header_len}): {path}", file=sys.stderr)
        sys.exit(1)
    header = json.loads(f.read(header_len).decode("utf-8"))
    if not isinstance(header, dict) or not header:
        sys.exit(1)
PYEOF
}

resolve_download_url() {
  local url="$1"
  # Only send HF_TOKEN during initial redirect lookup so signed CDN/Xet URLs never get an extra Authorization header
  if [[ -n "${HF_TOKEN:-}" && "$url" == https://huggingface.co/* ]]; then
    curl -fsSL -o /dev/null -w '%{url_effective}' -H "Authorization: Bearer ${HF_TOKEN}" "$url"
  else
    echo "$url"
  fi
}

download_file() {
  local url="$1"
  local dest="$2"
  local min_bytes="$3"
  local expected_sha256="$4"
  local fallback_url="${5:-}"

  local dir
  local base
  dir="$(dirname "$dest")"
  base="$(basename "$dest")"
  mkdir -p "$dir"

  if [[ -f "$dest" ]]; then
    if validate_safetensors "$dest" "$min_bytes"; then
      if [[ "$VERIFY_SHA256" == "true" ]]; then
        echo "[check] Verifying SHA-256 for ${base}..."
        if echo "${expected_sha256}  ${dest}" | sha256sum -c - >/dev/null 2>&1; then
          echo "[skip] ${base} already present and SHA-256 verified."
          return 0
        else
          echo "[warn] SHA-256 mismatch on ${dest}, re-downloading..."
          rm -f "$dest"
        fi
      else
        echo "[skip] ${base} already present and valid."
        return 0
      fi
    else
      echo "[warn] Existing ${dest} failed header check, re-downloading..."
      rm -f "$dest"
    fi
  fi

  local part="${dest}.part"
  local active_url
  active_url="$(resolve_download_url "$url")"

  echo "[download] ${base} -> ${dest}"
  if ! aria2c \
      -c \
      -x 8 \
      -s 8 \
      -k 16M \
      --file-allocation=none \
      --auto-file-renaming=false \
      --allow-overwrite=true \
      --retry-wait=5 \
      --max-tries=5 \
      --console-log-level=warn \
      --summary-interval=15 \
      -d "$dir" \
      -o "${base}.part" \
      "$active_url"; then
    if [[ -n "$fallback_url" ]]; then
      echo "[warn] Primary URL failed, trying fallback for ${base}..."
      rm -f "$part"
      active_url="$(resolve_download_url "$fallback_url")"
      aria2c \
        -c \
        -x 8 \
        -s 8 \
        -k 16M \
        --file-allocation=none \
        --auto-file-renaming=false \
        --allow-overwrite=true \
        --retry-wait=5 \
        --max-tries=5 \
        --console-log-level=warn \
        --summary-interval=15 \
        -d "$dir" \
        -o "${base}.part" \
        "$active_url"
    else
      echo "Error: Failed to download ${base}." >&2
      return 1
    fi
  fi

  if ! validate_safetensors "$part" "$min_bytes"; then
    echo "Error: Downloaded file ${part} is corrupted or incomplete." >&2
    return 1
  fi

  if [[ "$VERIFY_SHA256" == "true" || "$min_bytes" -lt 20000000 ]]; then
    echo "[check] Verifying SHA-256 for ${base}..."
    echo "${expected_sha256}  ${part}" | sha256sum -c -
  fi

  mv -f "$part" "$dest"
  echo "[done] ${dest}"
}

# 1. Diffusion Model: MiniMax H3 Ref2VA Pruned INT8 ConvRot (~21.0 GB)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
  "${MODELS_DIR}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors" \
  20000000000 \
  "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"

# 2. Text Encoder: Qwen3-VL 32B NVFP4 AWQ (~15.7 GB; works on both RTX 4090 & RTX 5090)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  "${MODELS_DIR}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors" \
  14000000000 \
  "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"

# 3. Video VAE FP16 (~5.21 GB)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors" \
  "${MODELS_DIR}/vae/minimax_h3_video_vae_fp16.safetensors" \
  4800000000 \
  "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"

# 4. Audio VAE FP32 (~605 MB)
download_file \
  "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors" \
  "${MODELS_DIR}/vae/minimax_h3_audio_vae_fp32.safetensors" \
  550000000 \
  "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"

# 5. 8-Step PDD Acceleration LoRA for Ref2VA (~1.66 GB, placed in models/loras for ComfyUI-H3-PowerLoraStack)
download_file \
  "https://huggingface.co/aptech0081/MiniMax-H3-PDD-ComfyUI/resolve/main/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors" \
  "${MODELS_DIR}/loras/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors" \
  1500000000 \
  "5531fa0da887c24ec0083b0050ea9e4ff03c479cfbe21ef586d1c5c79bdc78a1"

# 6. Small AdaLN SiLU time-embedding grid (~5.51 MB) for dense->curve PDD LoRA rebasing
download_file \
  "https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/a7624b4c00626a8ae7e78860769389d706565190/h3_silu_temb_grid.safetensors" \
  "${MODELS_DIR}/h3_adaln/h3_silu_temb_grid.safetensors" \
  5000000 \
  "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8" \
  "https://huggingface.co/deAPI-ai/minimax-h3-33b-int8/resolve/main/loras/h3_silu_temb_grid.safetensors"

echo ""
echo "All MiniMax-H3 models and LoRAs downloaded to ${MODELS_DIR} with zero cache overhead."
echo "Refresh your browser in ComfyUI (or run 'restart_comfyui') to see all files in dropdowns."