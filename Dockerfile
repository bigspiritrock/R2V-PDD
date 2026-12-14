# syntax=docker/dockerfile:1.7
FROM runpod/pytorch:1.0.3-cu1300-torch291-ubuntu2404

ARG COMFYUI_VERSION=v0.46.0
ARG SAGE_WHEEL_URL=https://github.com/kodxana/runpod-sageattention/releases/download/0.1.1/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl
ARG H3_GRID_URL=https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/a7624b4c00626a8ae7e78860769389d706565190/h3_silu_temb_grid.safetensors
ARG H3_GRID_SHA256=30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    COMFYUI_DIR=/opt/ComfyUI \
    WORKSPACE_DIR=/workspace

# 1. System tools & multimedia dependencies (ffmpeg + OpenCV libs + aria2 for fast zero-cache downloads)
RUN apt-get update && apt-get install -y --no-install-recommends \
        aria2 \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        jq \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        wget \
    && rm -rf /var/lib/apt/lists/*

# 2. Verify Python 3.12 ABI (matches cp312 SageAttention wheel)
RUN python3 -c "import sys; assert sys.version_info[:2] == (3, 12), sys.version"

# 3. Upgrade PyTorch to 2.10.0+cu130 (includes matching triton==3.6.0)
RUN python3 -m pip install --no-cache-dir --upgrade \
        torch==2.10.0+cu130 \
        torchvision==0.25.0+cu130 \
        torchaudio==2.10.0+cu130 \
        --extra-index-url https://download.pytorch.org/whl/cu130

# 4. Install premade SageAttention 2.2.0 sm90fix1 wheel (RTX 4090 SM89 + RTX 5090 SM120)
RUN curl -fL -o /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl "${SAGE_WHEEL_URL}" && \
    python3 -m pip install --no-cache-dir --no-deps \
        /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl && \
    rm -f /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl

# 5. Clone ComfyUI v0.46.0 and install dependencies (preserving PyTorch 2.10.0+cu130 & Triton)
RUN git clone --depth 1 --branch "${COMFYUI_VERSION}" https://github.com/Comfy-Org/ComfyUI.git "${COMFYUI_DIR}" && \
    grep -viE '^(torch|torchvision|torchaudio|triton|sageattention)([[:space:]]|[=<>~!]|$)' \
        "${COMFYUI_DIR}/requirements.txt" > /tmp/comfy_reqs.txt && \
    python3 -m pip install --no-cache-dir -r /tmp/comfy_reqs.txt && \
    if [ -f "${COMFYUI_DIR}/manager_requirements.txt" ]; then \
        grep -viE '^(torch|torchvision|torchaudio|triton|sageattention)([[:space:]]|[=<>~!]|$)' \
            "${COMFYUI_DIR}/manager_requirements.txt" > /tmp/manager_reqs.txt && \
        python3 -m pip install --no-cache-dir -r /tmp/manager_reqs.txt && \
        rm -f /tmp/manager_reqs.txt; \
    fi && \
    rm -f /tmp/comfy_reqs.txt

# 6. Install custom nodes
WORKDIR "${COMFYUI_DIR}/custom_nodes"
RUN git clone --depth 1 https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    for req in */requirements.txt; do \
        if [ -f "$req" ]; then \
            grep -viE '^(torch|torchvision|torchaudio|triton|sageattention)([[:space:]]|[=<>~!]|$)' \
                "$req" > /tmp/node_reqs.txt || true; \
            if [ -s /tmp/node_reqs.txt ]; then \
                python3 -m pip install --no-cache-dir -r /tmp/node_reqs.txt; \
            fi; \
            rm -f /tmp/node_reqs.txt; \
        fi; \
    done

# 7. Seed light-mode settings, workflows, and the small AdaLN grid safetensors
RUN mkdir -p /opt/comfyui-seed/workflows /opt/comfyui-seed/models/h3_adaln && \
    curl -fL -o /opt/comfyui-seed/models/h3_adaln/h3_silu_temb_grid.safetensors "${H3_GRID_URL}" && \
    echo "${H3_GRID_SHA256}  /opt/comfyui-seed/models/h3_adaln/h3_silu_temb_grid.safetensors" | sha256sum -c -

COPY docker/comfy.settings.json /opt/comfyui-seed/comfy.settings.json
COPY workflows/ /opt/comfyui-seed/workflows/
COPY scripts/download_models.sh /usr/local/bin/download_models.sh
COPY docker/restart_comfyui.sh /usr/local/bin/restart_comfyui
COPY docker/post_start.sh /post_start.sh

RUN chmod +x /usr/local/bin/download_models.sh /usr/local/bin/restart_comfyui /post_start.sh

# 8. Build-time verification (no GPU required)
RUN python3 -c "import importlib.util, torch, torchvision, torchaudio, triton, cv2; \
assert torch.__version__.startswith('2.10.0') and torch.version.cuda == '13.0', (torch.__version__, torch.version.cuda); \
for pkg in ('sageattention', 'comfy_kitchen', 'comfy_aimdo', 'aiohttp', 'safetensors'): \
    assert importlib.util.find_spec(pkg) is not None, f'Missing package: {pkg}'; \
print('Verified PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Triton:', triton.__version__)" && \
    python3 -m pip show sageattention && \
    python3 -m compileall -q "${COMFYUI_DIR}/custom_nodes/ComfyUI-H3-PowerLoraStack"

# 9. Ensure RunPod's /start.sh preserves SSH/Jupyter and runs /post_start.sh
RUN if [ ! -f /start.sh ]; then \
        echo "Expected /start.sh in RunPod base image" >&2; exit 1; \
    elif ! grep -q 'post_start.sh' /start.sh; then \
        mv /start.sh /opt/runpod_start.sh && \
        printf '#!/usr/bin/env bash\n/post_start.sh\nexec /opt/runpod_start.sh "$@"\n' > /start.sh && \
        chmod +x /start.sh; \
    fi

WORKDIR /workspace
EXPOSE 8188 8888 22
CMD ["/start.sh"]