# syntax=docker/dockerfile:1.7
FROM runpod/base:1.0.2-cuda1300-ubuntu2404

ARG COMFYUI_VERSION=v0.46.0
ARG TORCH_VERSION=2.10.0
ARG TORCHVISION_VERSION=0.25.0
ARG TORCHAUDIO_VERSION=2.10.0
ARG TRITON_VERSION=3.6.0
ARG SAGE_WHEEL_NAME=sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl
ARG SAGE_WHEEL_URL=https://github.com/kodxana/runpod-sageattention/releases/download/0.1.1/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg \
    HF_HUB_ENABLE_HF_TRANSFER=0

# 1. Ensure Python 3.12, build tools (Triton JIT), and video/audio runtime libs are installed
#    (leave /usr/bin/python untouched so /start.sh's `python -m jupyter lab` keeps working)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    build-essential \
    git \
    curl \
    wget \
    aria2 \
    ca-certificates \
    ffmpeg \
    libsndfile1 \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# 2. Create isolated Python 3.12 venv for ComfyUI + PyTorch 2.10.0+cu130 + Triton 3.6.0
RUN /usr/bin/python3.12 -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip wheel setuptools packaging ninja && \
    /opt/venv/bin/pip install \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        "torchaudio==${TORCHAUDIO_VERSION}" \
        "triton==${TRITON_VERSION}" \
        --index-url https://download.pytorch.org/whl/cu130

# 3. Install premade SageAttention 2.2.0 wheel
COPY wheels/ /tmp/wheels/
RUN if [ -f "/tmp/wheels/${SAGE_WHEEL_NAME}" ]; then \
        echo "Installing local SageAttention wheel..."; \
        /opt/venv/bin/pip install --no-deps "/tmp/wheels/${SAGE_WHEEL_NAME}"; \
    else \
        echo "Downloading SageAttention wheel from ${SAGE_WHEEL_URL}..."; \
        curl -fSL --retry 3 -o "/tmp/wheels/${SAGE_WHEEL_NAME}" "${SAGE_WHEEL_URL}"; \
        /opt/venv/bin/pip install --no-deps "/tmp/wheels/${SAGE_WHEEL_NAME}"; \
    fi && \
    rm -rf /tmp/wheels

# 4. Scope PyTorch/Triton/SageAttention version pins to /opt/venv only
RUN /opt/venv/bin/pip freeze | grep -E '^(torch|torchvision|torchaudio|triton|sageattention)==' > /etc/pip-constraints.txt && \
    printf '[global]\nconstraint = /etc/pip-constraints.txt\nextra-index-url = https://download.pytorch.org/whl/cu130\n' > /opt/venv/pip.conf && \
    cat /etc/pip-constraints.txt

# 5. Install ComfyUI v0.46.0 + ComfyUI-Manager + HuggingFace CLI with Xet support
WORKDIR /opt
RUN git clone https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI && \
    cd /opt/ComfyUI && \
    git checkout "${COMFYUI_VERSION}" && \
    /opt/venv/bin/pip install -r requirements.txt && \
    if [ -f manager_requirements.txt ]; then /opt/venv/bin/pip install -r manager_requirements.txt; fi && \
    /opt/venv/bin/pip install -U "huggingface_hub[hf_xet]>=1.0.0"

# 6. Install custom nodes listed in custom_nodes.txt
COPY custom_nodes.txt /opt/custom_nodes.txt
RUN /opt/venv/bin/pip install opencv-python-headless && \
    cd /opt/ComfyUI/custom_nodes && \
    while IFS= read -r repo || [ -n "$repo" ]; do \
        repo=$(echo "$repo" | sed 's/#.*//' | xargs); \
        [ -z "$repo" ] && continue; \
        dir=$(basename "$repo" .git); \
        echo "=== Cloning $repo -> $dir ==="; \
        git clone --depth 1 "$repo" "$dir"; \
        if [ -f "$dir/requirements.txt" ]; then \
            echo "=== Installing requirements for $dir ==="; \
            grep -viE '^(torch|torchvision|torchaudio|triton|sageattention|opencv-python)([=<>!~].*)?$' "$dir/requirements.txt" > /tmp/node_reqs.txt || true; \
            if [ -s /tmp/node_reqs.txt ]; then \
                /opt/venv/bin/pip install -r /tmp/node_reqs.txt; \
            fi; \
            rm -f /tmp/node_reqs.txt; \
        fi; \
    done < /opt/custom_nodes.txt

# 7. Register venv NVIDIA CUDA/cuDNN/NCCL shared libraries with ldconfig
RUN find /opt/venv/lib/python3.12/site-packages/nvidia -maxdepth 2 -type d -name lib 2>/dev/null > /etc/ld.so.conf.d/venv-nvidia.conf && \
    ldconfig

# 8. Bundle your ComfyUI workflows
COPY workflows/ /opt/workflows/
RUN mkdir -p /opt/ComfyUI/user/default/workflows && \
    cp -f /opt/workflows/*.json /opt/ComfyUI/user/default/workflows/ 2>/dev/null || true

# 9. Add RunPod model downloader & entrypoint
COPY scripts/download_models.sh /usr/local/bin/download_models
COPY scripts/entrypoint.sh /entrypoint.sh
RUN chmod +x /usr/local/bin/download_models /entrypoint.sh

# 10. Build-time sanity verification (no GPU required)
RUN /opt/venv/bin/python -c "import importlib.util, torch, triton; \
    assert torch.__version__.startswith('2.10.0+cu130'), torch.__version__; \
    assert triton.__version__.startswith('3.6.'), triton.__version__; \
    assert importlib.util.find_spec('sageattention') is not None; \
    print('Verified:', torch.__version__, 'triton:', triton.__version__)" && \
    /opt/venv/bin/pip show sageattention

WORKDIR /opt/ComfyUI
EXPOSE 8188 8888 22
ENTRYPOINT ["/entrypoint.sh"]
CMD []
