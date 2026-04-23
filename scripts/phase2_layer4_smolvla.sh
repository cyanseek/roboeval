#!/usr/bin/env bash
# Phase 2, Layer 4: install torch (Blackwell/sm_120 compatible) + lerobot + roboeval[smolvla],
# then run SmolVLA on LIBERO-Spatial. Logs to /workspace/phase2_layer4.log; look for "LAYER4_DONE".
#
# Assumes Layers 1 + 2 already succeeded (venv at /workspace/roboeval-env, LIBERO installed).

set -euo pipefail

LOG=/workspace/phase2_layer4.log
exec > >(tee -a "$LOG") 2>&1
echo "===== $(date -u +%FT%TZ)  phase2_layer4 START ====="

source /workspace/roboeval-env/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/workspace/hf-cache
export TRANSFORMERS_CACHE=/workspace/hf-cache
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false
mkdir -p /workspace/hf-cache

# --- 1. PyTorch with CUDA 12.8 wheels for the RTX 5090 (Blackwell, sm_120) ----
# The same combo we validated in scripts/_test_torch_blackwell.py.
pip install --quiet --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.7.1" "torchvision==0.22.1"

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available(),
      "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
PY

# --- 2. SmolVLA / lerobot stack ----------------------------------------------
# Pin the lerobot commit the community-validated SmolVLA LIBERO eval script used.
# (483be9a, see https://github.com/huggingface/lerobot/issues/1316)
pip install --quiet "huggingface_hub>=0.23" "hf_transfer" "safetensors>=0.4" "pillow>=10.0" \
                    "transformers==4.40.1" "tokenizers==0.19.1" "accelerate>=0.30" \
                    "sentencepiece" "protobuf" "datasets>=2.16,<3" "av==14.2.0" "draccus"

# lerobot itself; install from the pinned sha so the SmolVLAPolicy import path is stable.
pip install --quiet "git+https://github.com/huggingface/lerobot.git@483be9aac217c2d8ef16982490f22b2ad091ab46#egg=lerobot"

python - <<'PY'
from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
print("SmolVLAPolicy import OK ->", SmolVLAPolicy)
PY

# --- 3. Install our roboeval package in dev mode -----------------------------
cd /workspace/roboeval
pip install --quiet -e .
python -c "import roboeval; print('roboeval', roboeval.__version__)"
python -c "from roboeval.policies.smolvla import SmolVLAPolicy; print('roboeval SmolVLA adapter import OK')"

# --- 4. Pre-fetch the LIBERO-finetuned checkpoint ----------------------------
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
path = snapshot_download(
    "HuggingFaceVLA/smolvla_libero",
    cache_dir=os.environ["HF_HOME"],
)
print(f"smolvla_libero -> {path} in {time.time()-t0:.1f}s")
PY

# --- 5. Run the actual benchmark ---------------------------------------------
mkdir -p /workspace/roboeval/results
python /workspace/roboeval/scripts/run_smolvla_libero_spatial.py \
  --out /workspace/roboeval/results/smolvla_libero_spatial.json \
  --episodes-per-task 10 \
  --max-steps 220 \
  --seed 0 \
  --device cuda

echo "===== $(date -u +%FT%TZ)  LAYER4_DONE ====="
