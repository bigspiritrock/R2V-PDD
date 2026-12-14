FROM runpod/pytorch:1.0.3-cu1300-torch291-ubuntu2404

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_NO_CACHE_DIR=1 \
    PIP_CACHE_DIR=/tmp/pip-cache \
    UV_CACHE_DIR=/tmp/uv-cache \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu130 \
    HF_XET_HIGH_PERFORMANCE=1

ARG COMFYUI_VERSION=v0.46.0
ARG SAGE_WHEEL_URL=https://github.com/kodxana/runpod-sageattention/releases/download/0.1.1/sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl
ARG H3_GRID_SHA256=30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8

# 1. System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
        aria2 \
        build-essential \
        ca-certificates \
        curl \
        ffmpeg \
        git \
        libgl1 \
        libglib2.0-0 \
        libsndfile1 \
        python3-dev \
        util-linux \
        wget \
    && rm -rf /var/lib/apt/lists/*

# 2. Install PyTorch 2.10.0+cu130 + Triton 3.6.0 + TorchCodec 0.10.0
RUN python3 -m pip install --no-cache-dir --upgrade \
        "torch==2.10.0+cu130" \
        "torchvision==0.25.0+cu130" \
        "torchaudio==2.10.0+cu130" \
        "triton>=3.6.0,<3.7.0" \
        --index-url https://download.pytorch.org/whl/cu130 \
        --extra-index-url https://pypi.org/simple \
    && (python3 -m pip install --no-cache-dir --no-deps "torchcodec==0.10.0" --index-url https://download.pytorch.org/whl/cu130 \
        || python3 -m pip install --no-cache-dir --no-deps "torchcodec==0.10.0") \
    && python3 -c "import torch, torchvision, torchaudio, triton; \
        assert torch.__version__.startswith('2.10.0+cu130'), torch.__version__; \
        print('PyTorch:', torch.__version__, 'Torchvision:', torchvision.__version__, 'Torchaudio:', torchaudio.__version__, 'Triton:', triton.__version__)"

# Pin PyTorch & Triton so ComfyUI / custom nodes cannot overwrite them
RUN python3 -c "import torch, torchvision, torchaudio, triton; \
    print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\ntorchaudio=={torchaudio.__version__}\ntriton=={triton.__version__}')" \
    > /opt/pip-constraints.txt

ENV PIP_CONSTRAINT=/opt/pip-constraints.txt

# 3. Install premade SageAttention 2.2.0 wheel (RTX 4090 & RTX 5090)
RUN python3 -m pip install --no-cache-dir "${SAGE_WHEEL_URL}" \
    && python3 -c "import sageattention; print('SageAttention:', sageattention.__file__)"

# Expose CUDA 13 pip wheel shared libs
RUN printf "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib\n/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib\n/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib\n" \
    > /etc/ld.so.conf.d/nvidia-pip-cu13.conf && ldconfig

ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/lib/python3.12/dist-packages/nvidia/cu13/lib:/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib:/usr/local/lib/python3.12/dist-packages/nvidia/cudnn/lib

# 4. Install ComfyUI v0.46.0 + Manager requirements + audio helpers
RUN git clone --depth 1 --branch "${COMFYUI_VERSION}" https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI \
    && cd /opt/ComfyUI \
    && python3 -m pip install --no-cache-dir -r requirements.txt \
    && if [ -f manager_requirements.txt ]; then python3 -m pip install --no-cache-dir -r manager_requirements.txt; fi \
    && python3 -m pip install --no-cache-dir soundfile huggingface_hub hf_transfer \
    && python3 -c "import comfy_kitchen, comfy_aimdo; print('comfy-kitchen & comfy-aimdo OK')"

# 5. Install custom nodes
RUN cd /opt/ComfyUI/custom_nodes \
    && git clone --depth 1 https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack.git \
    && git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git \
    && git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
    && git clone --depth 1 https://github.com/rgthree/rgthree-comfy.git \
    && for d in /opt/ComfyUI/custom_nodes/*; do \
        if [ -f "$d/requirements.txt" ]; then \
            echo "Installing requirements for $d"; \
            python3 -m pip install --no-cache-dir -r "$d/requirements.txt"; \
        fi; \
    done

# 6. Pre-fetch the 5.26 MB AdaLN grid safetensors needed for dense->curve PDD LoRA porting
RUN mkdir -p /opt/h3_adaln \
    && (curl -fsSL -o /opt/h3_adaln/h3_silu_temb_grid.safetensors \
            "https://huggingface.co/deAPI-ai/minimax-h3-33b-int8/resolve/main/loras/h3_silu_temb_grid.safetensors" \
        || curl -fsSL -o /opt/h3_adaln/h3_silu_temb_grid.safetensors \
            "https://raw.githubusercontent.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo/a7624b4c00626a8ae7e78860769389d706565190/h3_silu_temb_grid.safetensors") \
    && echo "${H3_GRID_SHA256}  /opt/h3_adaln/h3_silu_temb_grid.safetensors" | sha256sum -c - \
    && cp /opt/h3_adaln/h3_silu_temb_grid.safetensors /opt/ComfyUI/custom_nodes/ComfyUI-H3-PowerLoraStack/h3_silu_temb_grid.safetensors

# 7. Bake config, workflows, download script, and RunPod /post_start.sh hook
COPY config/comfy.settings.json /opt/config/comfy.settings.json
COPY workflows/ /opt/workflows/
COPY scripts/download_models.sh /opt/scripts/download_models.sh
COPY scripts/start_comfy.sh /opt/start_comfy.sh

RUN chmod +x /opt/scripts/download_models.sh /opt/start_comfy.sh \
    && ln -sf /opt/scripts/download_models.sh /usr/local/bin/download-h3-models \
    && if [ -f /post_start.sh ]; then mv /post_start.sh /post_start.base.sh; fi \
    && printf '#!/usr/bin/env bash\nexec /opt/start_comfy.sh --from-post-start\n' > /post_start.sh \
    && chmod +x /post_start.sh \
    && rm -rf /tmp/pip-cache /tmp/uv-cache

ENV PIP_CACHE_DIR=/workspace/.cache/pip \
    UV_CACHE_DIR=/workspace/.cache/uv \
    HF_HOME=/workspace/.cache/huggingface \
    AUTO_DOWNLOAD_MODELS=true \
    AUTO_DOWNLOAD_MODE=sync \
    H3_USE_INT8_TE=false

WORKDIR /opt/ComfyUI
EXPOSE 8188 8888 22

# Keep RunPod's native /start.sh as CMD; it calls /post_start.sh automatically
CMD ["/start.sh"]
