# Dockerfile pinning the exact stack that produced
# results/smolvla_libero_spatial.json (79/100 on LIBERO-Spatial).
#
# Build:
#   docker build -f Dockerfile -t roboeval:smolvla .
#
# Run (requires NVIDIA Container Toolkit, Blackwell-class GPU recommended
# since torch is built for cu128):
#   docker run --rm --gpus all \
#     -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
#     -v $PWD/results:/workspace/roboeval/results \
#     roboeval:smolvla \
#     python scripts/run_smolvla_libero_spatial.py \
#       --out results/smolvla_libero_spatial.repro.json \
#       --episodes-per-task 10 --max-steps 220 --seed 0
#
# Wallclock: ~110 min on an RTX 5090.

FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    HF_HUB_ENABLE_HF_TRANSFER=1

# System deps for MuJoCo (EGL headless), robosuite, and LIBERO.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3.12-dev python3-pip \
        git build-essential pkg-config \
        libegl1 libegl-dev libgles2-mesa-dev libgl1 libglib2.0-0 \
        libosmesa6-dev libxcursor1 libxinerama1 libxrandr2 libxi6 \
        libxxf86vm1 libsm6 libxext6 libxrender1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Match the venv layout used on the original Vast.ai pod so paths in the
# manifest line up. Not strictly required, just makes diffs easier.
RUN python3.12 -m venv /workspace/roboeval-env
ENV PATH="/workspace/roboeval-env/bin:${PATH}" \
    VIRTUAL_ENV="/workspace/roboeval-env"

WORKDIR /workspace

# Pinned PyTorch nightly for Blackwell (sm_120). cu128 wheel.
RUN pip install --upgrade pip wheel setuptools \
 && pip install \
        --index-url https://download.pytorch.org/whl/nightly/cu128 \
        torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.1

# Python deps for the SmolVLA + LIBERO stack, pinned to the exact versions
# captured in results/smolvla_libero_spatial.json. lerobot is pinned by
# commit because the on-disk SmolVLA loader changes between releases.
RUN pip install \
        numpy==2.4.4 \
        scipy==1.17.1 \
        pillow==12.2.0 \
        einops==0.8.2 \
        accelerate==1.13.0 \
        safetensors==0.7.0 \
        tokenizers==0.22.2 \
        transformers==5.6.0 \
        huggingface_hub==1.11.0 \
        hf_transfer==0.1.9 \
        draccus==0.10.0 \
        gym==0.25.2 \
        gymnasium==0.29.1 \
        mujoco==3.2.7 \
        robosuite==1.4.1 \
 && pip install \
        "lerobot @ git+https://github.com/huggingface/lerobot.git@483be9aac217c2d8ef16982490f22b2ad091ab46"

# LIBERO is editable-installed from a pinned commit; expose it on the
# python path the same way the bare-metal setup does.
RUN git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git /workspace/LIBERO \
 && cd /workspace/LIBERO \
 && git checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01 \
 && pip install -e . \
 && echo "/workspace/LIBERO" > /workspace/roboeval-env/lib/python3.12/site-packages/libero.pth

# Install roboeval itself last so source edits don't bust the heavy layers.
COPY pyproject.toml README.md /workspace/roboeval/
COPY src /workspace/roboeval/src
COPY scripts /workspace/roboeval/scripts
COPY tests /workspace/roboeval/tests
COPY schema.json /workspace/roboeval/schema.json
WORKDIR /workspace/roboeval
RUN pip install -e ".[smolvla]"

# Default: print the policies + suites we ship and the pinned versions.
CMD ["bash", "-lc", "roboeval list policies && roboeval list suites && python -c 'import torch, lerobot, mujoco, robosuite; print(\"torch\", torch.__version__, \"cuda?\", torch.cuda.is_available()); print(\"lerobot\", lerobot.__version__); print(\"mujoco\", mujoco.__version__); print(\"robosuite\", robosuite.__version__)'"]
