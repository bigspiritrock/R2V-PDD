#!/usr/bin/env bash
set -euo pipefail

start_comfyui() {
    set -euo pipefail

    local COMFY_DIR="/opt/ComfyUI"
    local VENV_DIR="/opt/venv"

    export PATH="${VENV_DIR}/bin:${PATH}"
    export PIP_CONSTRAINT="/etc/pip-constraints.txt"

    # Persist models, inputs, outputs, workflows, and extra custom nodes on RunPod /workspace
    if [[ -d /workspace && -w /workspace ]]; then
        mkdir -p \
            /workspace/models/diffusion_models \
            /workspace/models/text_encoders \
            /workspace/models/vae \
            /workspace/models/loras \
            /workspace/models/h3_adaln \
            /workspace/models/pdd_acc \
            /workspace/models/embeddings \
            /workspace/models/latent_upscale_models \
            /workspace/models/model_patches \
            /workspace/models/checkpoints \
            /workspace/models/upscale_models \
            /workspace/models/clip_vision \
            /workspace/models/controlnet \
            /workspace/output \
            /workspace/input \
            /workspace/workflows \
            /workspace/custom_nodes

        for sub in models output input; do
            target="/workspace/${sub}"
            link="${COMFY_DIR}/${sub}"
            if [[ ! -L "${link}" ]]; then
                rm -rf "${link}"
                ln -s "${target}" "${link}"
            fi
        done

        # Seed baked workflows into /workspace/workflows without overwriting user edits
        if compgen -G "/opt/workflows/*.json" > /dev/null; then
            cp -n /opt/workflows/*.json /workspace/workflows/ || true
        fi

        mkdir -p "${COMFY_DIR}/user/default"
        if [[ ! -L "${COMFY_DIR}/user/default/workflows" ]]; then
            rm -rf "${COMFY_DIR}/user/default/workflows"
            ln -s /workspace/workflows "${COMFY_DIR}/user/default/workflows"
        fi

# Allow extra user-installed custom nodes on /workspace to persist alongside baked ones
        cat > "${COMFY_DIR}/extra_model_paths.yaml" <<'EOF'
workspace_custom_nodes:
  base_path: /workspace
  custom_nodes: custom_nodes
EOF

        ln -sf /var/log/comfyui.log /workspace/comfyui.log || true
    fi

    # Optional automatic model download on pod boot: set AUTO_DOWNLOAD_MODELS=1
    if [[ "${AUTO_DOWNLOAD_MODELS:-0}" == "1" ]]; then
        /usr/local/bin/download_models
    fi

    # Runtime GPU / stack diagnostics
    "${VENV_DIR}/bin/python" - <<'PY'
import torch, triton, sageattention
print(f"[Startup] PyTorch={torch.__version__} | CUDA={torch.version.cuda} | Triton={triton.__version__} | SageAttention={getattr(sageattention, '__version__', 'installed')}")
if torch.cuda.is_available():
    print(f"[Startup] GPU={torch.cuda.get_device_name(0)} | CC={torch.cuda.get_device_capability(0)}")
else:
    print("[Startup] WARNING: CUDA GPU not visible to PyTorch! Verify RunPod host driver supports CUDA 13.0+.")
PY

    # Keep --use-sage-attention off by default since Patch Sage Attention KJ handles it in-graph.
    # Pass extra flags via COMFYUI_ARGS, e.g. COMFYUI_ARGS="--reserve-vram 1 --vram-headroom 1"
    local DEFAULT_ARGS="--listen 0.0.0.0 --port 8188 --enable-manager --preview-method auto"
    # shellcheck disable=SC2086
    exec "${VENV_DIR}/bin/python" "${COMFY_DIR}/main.py" ${DEFAULT_ARGS} ${COMFYUI_ARGS:-}
}

# Launch ComfyUI setup + server in the background
( start_comfyui ) </dev/null >/var/log/comfyui.log 2>&1 &

echo "[Entrypoint] ComfyUI starting in background (tail -f /var/log/comfyui.log)"
echo "[Entrypoint] Handing off to /start.sh for SSH & JupyterLab..."

exec /start.sh "$@"
