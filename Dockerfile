# syntax=docker/dockerfile:1.7
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG COMFYUI_VERSION=v0.46.0
ARG SAGE_WHEEL_NAME=sageattention-2.2.0+torch2.10.0.cu130.sm90fix1-cp312-cp312-linux_x86_64.whl
ARG SAGE_WHEEL_URL=https://github.com/kodxana/runpod-sageattention/releases/download/0.1.1/${SAGE_WHEEL_NAME}

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    HF_HOME=/workspace/.cache/huggingface \
    PATH="/opt/venv/bin:/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}"

# 1. System packages (Python 3.12, compiler for Triton JIT, ffmpeg/OpenCV libs, rsync/curl)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-venv \
    python3-dev \
    python3-pip \
    git \
    curl \
    wget \
    ca-certificates \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    build-essential \
    pkg-config \
    rsync \
    && rm -rf /var/lib/apt/lists/*

# 2. Python 3.12 virtualenv + PyTorch 2.10.0 (cu130) + Triton
RUN python3 -m venv /opt/venv && \
    pip install --upgrade pip wheel setuptools && \
    pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
        --index-url https://download.pytorch.org/whl/cu130 && \
    python -c "import triton; print('Triton preinstalled:', triton.__version__)" || \
        pip install "triton>=3.6,<3.7" && \
    pip freeze | grep -E '^(torch|torchvision|torchaudio|pytorch-triton|triton)==' > /opt/comfyui-runtime-constraints.txt && \
    cat /opt/comfyui-runtime-constraints.txt

ENV PIP_CONSTRAINT=/opt/comfyui-runtime-constraints.txt

# 3. Install premade SageAttention wheel (local wheels/ copy if provided, else GitHub release)
COPY wheels/ /tmp/wheels/
RUN set -eux; \
    if [ -f "/tmp/wheels/${SAGE_WHEEL_NAME}" ]; then \
        pip install "/tmp/wheels/${SAGE_WHEEL_NAME}"; \
    else \
        curl -fL --retry 3 --retry-delay 5 -o "/tmp/${SAGE_WHEEL_NAME}" "${SAGE_WHEEL_URL}"; \
        pip install "/tmp/${SAGE_WHEEL_NAME}"; \
        rm -f "/tmp/${SAGE_WHEEL_NAME}"; \
    fi; \
    rm -rf /tmp/wheels

# 4. Install ComfyUI v0.46.0 + Manager requirements + HuggingFace CLI (with hf_xet)
RUN git clone --branch "${COMFYUI_VERSION}" --depth 1 https://github.com/Comfy-Org/ComfyUI.git /opt/ComfyUI && \
    pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r /opt/ComfyUI/requirements.txt && \
    if [ -f /opt/ComfyUI/manager_requirements.txt ]; then \
        pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r /opt/ComfyUI/manager_requirements.txt; \
    fi && \
    pip install -U "huggingface_hub[hf_xet]"

# 5. Install Custom Nodes
WORKDIR /opt/ComfyUI/custom_nodes

# 5a. MiniMax H3 Power LoRA Stack (handles quantized runtime branch + dense->curve AdaLN + PDD head bank)
RUN git clone --depth 1 https://github.com/cicalooo/ComfyUI-H3-PowerLoraStack.git && \
    if [ -f ComfyUI-H3-PowerLoraStack/requirements.txt ]; then \
        pip install -r ComfyUI-H3-PowerLoraStack/requirements.txt; \
    fi

# 5b. KJNodes (provides "Patch Sage Attention KJ")
RUN git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && \
    pip install -r ComfyUI-KJNodes/requirements.txt

# 5c. VideoHelperSuite (recommended for VHS_LoadVideo / VHS_VideoCombine in H3 workflows)
RUN git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    pip install -r ComfyUI-VideoHelperSuite/requirements.txt

# 6. Sanity check core Python packages (without requiring a GPU during docker build)
RUN python -c "import importlib.util, torch, triton; \
    assert importlib.util.find_spec('sageattention') is not None; \
    print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda, 'Triton:', triton.__version__)" && \
    pip show sageattention

# 7. Bundle user workflow(s) and scripts
COPY workflows/ /opt/workflows/
COPY download_models.sh /usr/local/bin/download_models.sh
COPY entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/download_models.sh /usr/local/bin/entrypoint.sh

WORKDIR /workspace
EXPOSE 8188

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
