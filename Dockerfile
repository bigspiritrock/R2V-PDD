FROM runpod/pytorch:1.0.3-cu1300-torch291-ubuntu2404

ARG COMFYUI_VERSION="v0.46.0"
ARG SAGEATTENTION_WHEEL_URL="https://github.com/kodxana/runpod-sageattention/releases/download/0.1.1/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl"
ARG H3_TEMB_GRID_URL="https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/a7624b4c00626a8ae7e78860769389d706565190/h3_silu_temb_grid.safetensors"
ARG H3_TEMB_GRID_SHA256="30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

# System dependencies: ffmpeg (video/audio muxing), aria2 (fast space-efficient downloads),
# build tools + python3-dev + ninja (Triton JIT / torch.compile), libsndfile1 (audio VAE/nodes)
RUN apt-get update && apt-get install -y --no-install-recommends \
    aria2 \
    build-essential \
    ca-certificates \
    curl \
    ffmpeg \
    git \
    jq \
    libgl1 \
    libglib2.0-0 \
    libsndfile1 \
    ninja-build \
    python3-dev \
    python3-venv \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Create clean Python 3.12 venv (isolates from base image torch 2.9.1) & install PyTorch 2.10.0+cu130 + Triton
RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/python -c "import sys; assert sys.version_info[:2] == (3, 12), f'Expected Python 3.12, got {sys.version}'" && \
    /opt/venv/bin/pip install --upgrade pip setuptools wheel && \
    /opt/venv/bin/pip install \
      torch==2.10.0+cu130 \
      torchvision==0.25.0+cu130 \
      torchaudio==2.10.0+cu130 \
      --index-url https://download.pytorch.org/whl/cu130 && \
    /opt/venv/bin/python -c "import torch, torchvision, torchaudio, triton; print('torch:', torch.__version__, 'triton:', triton.__version__)"

# Pin torch/torchvision/torchaudio/triton so ComfyUI or custom nodes cannot overwrite them
RUN /opt/venv/bin/python -c "import importlib.metadata as m; pkgs = ['torch', 'torchvision', 'torchaudio', 'triton']; print('\n'.join(f'{p}=={m.version(p)}' for p in pkgs))" > /opt/pip-constraints.txt && \
    cat /opt/pip-constraints.txt

ENV PIP_CONSTRAINT=/opt/pip-constraints.txt

# Install premade SageAttention 2.2.0 wheel (SM80/86/89/90a-fix/120 for RTX 4090 & 5090)
RUN curl -fL --retry 5 -o /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl "${SAGEATTENTION_WHEEL_URL}" && \
    /opt/venv/bin/pip install --no-deps /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl && \
    rm -f /tmp/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl && \
    /opt/venv/bin/pip show sageattention

# Clone ComfyUI v0.46.0 into /opt/ComfyUI and install requirements + built-in Manager requirements
RUN git clone --branch "${COMFYUI_VERSION}" --depth 1 https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI && \
    grep -viE '^(torch|torchvision|torchaudio|triton)([<>=!~[:space:]]|$)' /opt/ComfyUI/requirements.txt > /tmp/comfy_reqs.txt && \
    /opt/venv/bin/pip install -c /opt/pip-constraints.txt -r /tmp/comfy_reqs.txt && \
    rm -f /tmp/comfy_reqs.txt && \
    if [ -f /opt/ComfyUI/manager_requirements.txt ]; then \
        /opt/venv/bin/pip install -c /opt/pip-constraints.txt -r /opt/ComfyUI/manager_requirements.txt; \
    fi

# Install required & recommended custom nodes for H3 Ref2VA + PDD + Patch Sage Attention KJ
RUN set -eux; \
    cd /opt/ComfyUI/custom_nodes; \
    for repo in \
        "https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack.git" \
        "https://github.com/kijai/ComfyUI-KJNodes.git" \
        "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git" \
        "https://github.com/rgthree/rgthree-comfy.git" \
        "https://github.com/pythongosssss/ComfyUI-Custom-Scripts.git" \
    ; do \
        name="$(basename "$repo" .git)"; \
        git clone --depth 1 "$repo" "$name"; \
        if [ -f "$name/requirements.txt" ]; then \
            grep -viE '^(torch|torchvision|torchaudio|triton)([<>=!~[:space:]]|$)' "$name/requirements.txt" > /tmp/node_reqs.txt || true; \
            if [ -s /tmp/node_reqs.txt ]; then \
                /opt/venv/bin/pip install -c /opt/pip-constraints.txt -r /tmp/node_reqs.txt; \
            fi; \
            rm -f /tmp/node_reqs.txt; \
        fi; \
    done

# Bake small AdaLN grid file (~5.26 MB) needed by ComfyUI-H3-PowerLoraStack for dense PDD LoRA -> pruned base
RUN curl -fL --retry 5 -o /opt/ComfyUI/custom_nodes/ComfyUI-H3-PowerLoraStack/h3_silu_temb_grid.safetensors "${H3_TEMB_GRID_URL}" && \
    echo "${H3_TEMB_GRID_SHA256}  /opt/ComfyUI/custom_nodes/ComfyUI-H3-PowerLoraStack/h3_silu_temb_grid.safetensors" | sha256sum -c -

# Sanity-check Python packages (note: GPU CUDA init skipped during build)
RUN /opt/venv/bin/python -c "import torch, triton, comfy_kitchen, importlib.metadata as m; print('torch:', torch.__version__, 'triton:', triton.__version__, 'sageattention:', m.version('sageattention'), 'comfy-kitchen:', m.version('comfy-kitchen'))"

# Ensure SSH/login shells also get /opt/venv on PATH
RUN printf 'export VIRTUAL_ENV=/opt/venv\nexport PATH="/opt/venv/bin:$PATH"\nexport PIP_CONSTRAINT=/opt/pip-constraints.txt\n' >> /etc/bash.bashrc && \
    printf 'export VIRTUAL_ENV=/opt/venv\nexport PATH="/opt/venv/bin:$PATH"\nexport PIP_CONSTRAINT=/opt/pip-constraints.txt\n' > /etc/profile.d/venv.sh && \
    chmod +x /etc/profile.d/venv.sh

# Copy user workflows and Pod lifecycle / download scripts
COPY workflows/ /opt/workflows/
COPY scripts/ /opt/scripts/
RUN chmod +x /opt/scripts/*.sh && \
    ln -sf /opt/scripts/download_models.sh /usr/local/bin/download-h3-models && \
    ln -sf /opt/scripts/start_comfyui.sh /usr/local/bin/comfyui-start && \
    ln -sf /opt/scripts/stop_comfyui.sh /usr/local/bin/comfyui-stop && \
    ln -sf /opt/scripts/restart_comfyui.sh /usr/local/bin/comfyui-restart

EXPOSE 8188 8888

CMD ["/opt/scripts/pod_entrypoint.sh"]
