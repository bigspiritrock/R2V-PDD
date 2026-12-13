#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="/opt/ComfyUI"

# Optional SSH setup on RunPod if PUBLIC_KEY is provided
if [[ -n "${PUBLIC_KEY:-}" ]]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    echo "${PUBLIC_KEY}" > /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    mkdir -p /run/sshd
    /usr/sbin/sshd || true
fi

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
  custom_nodes: /workspace/custom_nodes
EOF
fi

# Optional automatic model download on pod boot: set AUTO_DOWNLOAD_MODELS=1
if [[ "${AUTO_DOWNLOAD_MODELS:-0}" == "1" ]]; then
    /usr/local/bin/download_models
fi

# Print runtime GPU / stack diagnostics
python - <<'PY'
import torch, triton, sageattention
print(f"[Startup] PyTorch={torch.__version__} | CUDA={torch.version.cuda} | Triton={triton.__version__} | SageAttention={getattr(sageattention, '__version__', 'installed')}")
if torch.cuda.is_available():
    print(f"[Startup] GPU={torch.cuda.get_device_name(0)} | CC={torch.cuda.get_device_capability(0)}")
else:
    print("[Startup] WARNING: CUDA GPU not visible to PyTorch! Verify RunPod host driver supports CUDA 13.0+.")
PY

# Keep --use-sage-attention off by default since Patch Sage Attention KJ node handles it in-graph.
# Pass extra flags via COMFYUI_ARGS, e.g. COMFYUI_ARGS="--reserve-vram 1 --vram-headroom 1"
DEFAULT_ARGS="--listen 0.0.0.0 --port 8188 --enable-manager --preview-method auto"
# shellcheck disable=SC2086
exec python "${COMFY_DIR}/main.py" ${DEFAULT_ARGS} ${COMFYUI_ARGS:-}
