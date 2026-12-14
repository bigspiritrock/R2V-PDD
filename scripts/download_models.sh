#!/usr/bin/env bash
set -euo pipefail

# Space-efficient RunPod Pod model downloader for MiniMax H3 Ref2VA (INT8 Pruned + 8-step PDD + FP16 Video VAE)
# Usage:
#   download-h3-models            # Standard setup (RTX 4090 & RTX 5090, ~45 GB total)
#   download-h3-models --int8-te  # Optional: use 27.1 GB int8_convrot text encoder instead of 15.7 GB nvfp4_awq

USE_INT8_TE="${H3_USE_INT8_TE:-false}"
for arg in "$@"; do
    case "$arg" in
        --int8-te) USE_INT8_TE=true ;;
        -h|--help)
            echo "Usage: $0 [--int8-te]"
            echo "  --int8-te   Download qwen3vl_32b_minimax_h3_int8_convrot.safetensors (27.1 GB)"
            echo "              instead of qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors (15.7 GB, works on 4090 & 5090)"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

WORKSPACE="${RP_WORKSPACE:-/workspace}"

# Match the active models directory (reuse /workspace/ComfyUI/models if already used)
if [[ -n "${MODELS_DIR:-}" ]]; then
    TARGET_MODELS="${MODELS_DIR}"
elif [[ -L /opt/ComfyUI/models ]]; then
    TARGET_MODELS="$(readlink -f /opt/ComfyUI/models)"
elif [[ -d "${WORKSPACE}/ComfyUI/models" && ! -d "${WORKSPACE}/models" ]]; then
    TARGET_MODELS="${WORKSPACE}/ComfyUI/models"
else
    TARGET_MODELS="${WORKSPACE}/models"
fi

if [[ ! -d "${WORKSPACE}" ]]; then
    echo "ERROR: ${WORKSPACE} does not exist. Attach a RunPod volume disk at /workspace." >&2
    exit 1
fi

STAGE_DIR="${TARGET_MODELS}/.downloading"
mkdir -p \
    "${TARGET_MODELS}/diffusion_models" \
    "${TARGET_MODELS}/text_encoders" \
    "${TARGET_MODELS}/vae" \
    "${TARGET_MODELS}/loras" \
    "${TARGET_MODELS}/h3_adaln" \
    "${STAGE_DIR}"

# Prevent concurrent download runs from clobbering .part files
LOCK_FILE="${TARGET_MODELS}/.download.lock"
exec 9>"${LOCK_FILE}"
flock 9

verify_safetensors() {
    local filepath="$1"
    local min_bytes="$2"
    local expected_sha="${3:-}"

    python3 - "$filepath" "$min_bytes" "$expected_sha" <<'PY'
import hashlib, json, os, struct, sys

path = sys.argv[1]
min_bytes = int(sys.argv[2])
expected_sha = sys.argv[3].strip()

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
    if header_len == 0 or header_len > 100_000_000 or 8 + header_len > size:
        print(f"Invalid safetensors header in {path}", file=sys.stderr)
        sys.exit(1)
    header_bytes = f.read(header_len)
    json.loads(header_bytes.decode("utf-8"))

if expected_sha:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest()
    if actual != expected_sha:
        print(f"SHA256 mismatch for {path}: expected {expected_sha}, got {actual}", file=sys.stderr)
        sys.exit(1)
PY
}

# Build manifest: "dest|url|min_bytes|approx_bytes|sha256"
ITEMS=(
    "${TARGET_MODELS}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors|19000000000|20970000000|"
    "${TARGET_MODELS}/vae/minimax_h3_video_vae_fp16.safetensors|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors|4500000000|5210000000|"
    "${TARGET_MODELS}/vae/minimax_h3_audio_vae_fp32.safetensors|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors|500000000|578000000|"
    "${TARGET_MODELS}/loras/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors|https://huggingface.co/aptech0081/MiniMax-H3-PDD-ComfyUI/resolve/main/minimax_h3_ref2va_pdd_acc_8step_comfyui.safetensors|1000000000|2550000000|5531fa0da887c24ec0083b0050ea9e4ff03c479cfbe21ef586d1c5c79bdc78a1"
)

if [[ "${USE_INT8_TE}" == "true" ]]; then
    ITEMS+=("${TARGET_MODELS}/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors|25000000000|27100000000|")
else
    ITEMS+=("${TARGET_MODELS}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors|14000000000|15690000000|")
fi

# Calculate remaining space needed (only for missing models, minus any already-allocated .part files)
NEEDED_BYTES=0
for entry in "${ITEMS[@]}"; do
    IFS='|' read -r dest url min_bytes approx_bytes expected_sha <<< "$entry"
    if [[ -f "$dest" ]] && verify_safetensors "$dest" "$min_bytes" ""; then
        continue
    fi
    stage_file="${STAGE_DIR}/$(basename "$dest").part"
    part_bytes=0
    if [[ -f "$stage_file" ]]; then
        part_bytes=$(stat -c %s "$stage_file" 2>/dev/null || echo 0)
    fi
    rem=$(( approx_bytes - part_bytes ))
    if (( rem > 0 )); then
        NEEDED_BYTES=$(( NEEDED_BYTES + rem ))
    fi
done

FREE_BYTES=$(df -Pk "${TARGET_MODELS}" | awk 'NR==2 {printf "%.0f", $4 * 1024}')
FREE_GB=$(( FREE_BYTES / 1024 / 1024 / 1024 ))
NEEDED_GB=$(( (NEEDED_BYTES + 1073741823) / 1024 / 1024 / 1024 ))

echo "[download_models] Target: ${TARGET_MODELS} | Free: ${FREE_GB} GiB | Remaining needed: ~${NEEDED_GB} GiB"
if (( NEEDED_BYTES > 0 && FREE_BYTES < NEEDED_BYTES )); then
    echo "ERROR: Insufficient free space on ${TARGET_MODELS}. Need ~${NEEDED_GB} GiB more, have ${FREE_GB} GiB free." >&2
    exit 1
fi

download_file() {
    local dest="$1"
    local url="$2"
    local min_bytes="$3"
    local expected_sha="${4:-}"
    local file
    local stage_file
    file="$(basename "$dest")"
    stage_file="${STAGE_DIR}/${file}.part"

    # Instant header check on existing completed model
    if [[ -f "$dest" ]] && verify_safetensors "$dest" "$min_bytes" ""; then
        echo "[SKIP] Already present & valid: $dest"
        rm -f "${stage_file}" "${stage_file}.aria2"
        return 0
    fi

    echo "[DOWN] ${file} -> ${dest}"
    local auth_args=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
        auth_args=(--header="Authorization: Bearer ${HF_TOKEN}")
    fi

    local attempt=1
    local max_attempts=3
    while (( attempt <= max_attempts )); do
        if command -v aria2c >/dev/null 2>&1; then
            if aria2c \
                --continue=true \
                --allow-overwrite=false \
                --auto-file-renaming=false \
                --max-connection-per-server=16 \
                --split=16 \
                --min-split-size=8M \
                --max-tries=5 \
                --retry-wait=3 \
                --console-log-level=warn \
                --summary-interval=15 \
                "${auth_args[@]}" \
                --dir="${STAGE_DIR}" \
                --out="${file}.part" \
                "$url"; then
                break
            fi
        else
            local curl_auth=()
            if [[ -n "${HF_TOKEN:-}" ]]; then
                curl_auth=(-H "Authorization: Bearer ${HF_TOKEN}")
            fi
            if curl -fL -C - "${curl_auth[@]}" -o "${stage_file}" "$url"; then
                break
            fi
        fi

        echo "[WARN] Download attempt ${attempt}/${max_attempts} failed for ${file}; retrying in 5s..." >&2
        attempt=$(( attempt + 1 ))
        sleep 5
    done

    rm -f "${stage_file}.aria2"

    if ! verify_safetensors "${stage_file}" "$min_bytes" "$expected_sha"; then
        echo "ERROR: Verification failed for ${file}. Removing corrupt partial file." >&2
        rm -f "${stage_file}" "${stage_file}.aria2"
        exit 1
    fi

    # Atomic rename on the same volume disk (0 extra bytes used)
    mv -f "${stage_file}" "${dest}"
    echo "[ OK ] Ready: ${dest}"
}

# Download all large models
for entry in "${ITEMS[@]}"; do
    IFS='|' read -r dest url min_bytes approx_bytes expected_sha <<< "$entry"
    download_file "$dest" "$url" "$min_bytes" "$expected_sha"
done

# Ensure the small 5.26 MB AdaLN SiLU time-embedding grid is present
GRID_DEST="${TARGET_MODELS}/h3_adaln/h3_silu_temb_grid.safetensors"
GRID_SHA="30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
if [[ -f "${GRID_DEST}" ]] && verify_safetensors "${GRID_DEST}" 4000000 ""; then
    echo "[SKIP] Already present & valid: ${GRID_DEST}"
elif [[ -f /opt/h3_adaln/h3_silu_temb_grid.safetensors ]] && verify_safetensors "/opt/h3_adaln/h3_silu_temb_grid.safetensors" 4000000 "${GRID_SHA}"; then
    cp -f /opt/h3_adaln/h3_silu_temb_grid.safetensors "${GRID_DEST}"
    echo "[ OK ] Seeded: ${GRID_DEST}"
else
    download_file \
        "${GRID_DEST}" \
        "https://huggingface.co/deAPI-ai/minimax-h3-33b-int8/resolve/main/loras/h3_silu_temb_grid.safetensors" \
        4000000 \
        "${GRID_SHA}"
fi

rmdir "${STAGE_DIR}" 2>/dev/null || true

echo ""
echo "[download_models] All MiniMax H3 Ref2VA PDD models are ready in: ${TARGET_MODELS}"
du -sh "${TARGET_MODELS}"