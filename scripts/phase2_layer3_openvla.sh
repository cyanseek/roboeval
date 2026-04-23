#!/usr/bin/env bash
# Phase 2, Layer 3: install PyTorch + OpenVLA deps, download OpenVLA-7b weights to /workspace/hf-cache,
# run a single-image inference smoke test (no env loop yet — just verify the model produces a 7-dim action).
# Logs to /workspace/phase2_layer3.log. Look for "LAYER3_DONE".
#
# This is the long step (~5-15 min: ~15 GB model download from HF + torch install).

set -euo pipefail

LOG=/workspace/phase2_layer3.log
exec > >(tee -a "$LOG") 2>&1
echo "===== $(date -u +%FT%TZ)  phase2_layer3 START ====="

source /workspace/roboeval-env/bin/activate
export MUJOCO_GL=egl
export HF_HOME=/workspace/hf-cache
export HF_HUB_ENABLE_HF_TRANSFER=1
mkdir -p /workspace/hf-cache

# --- 1. PyTorch with CUDA 12.x for the 5090 (Blackwell needs cu124+) ----------
# RTX 5090 is sm_120 — needs PyTorch >= 2.5 with CUDA 12.4+ wheels.
pip install --quiet --index-url https://download.pytorch.org/whl/cu124 \
  "torch==2.5.1" "torchvision==0.20.1"

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# --- 2. OpenVLA model deps ----------------------------------------------------
pip install --quiet \
  "transformers==4.40.1" \
  "tokenizers==0.19.1" \
  "accelerate==0.32.0" \
  "timm==0.9.10" \
  "huggingface_hub" \
  "hf_transfer" \
  "sentencepiece" \
  "protobuf"

# --- 3. Download OpenVLA-7b (the real time-cost) ------------------------------
echo "--- downloading openvla/openvla-7b to $HF_HOME ... ---"
python - <<'PY'
import os, time
from huggingface_hub import snapshot_download
t0 = time.time()
path = snapshot_download(
    "openvla/openvla-7b",
    cache_dir=os.environ["HF_HOME"],
    allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "tokenizer*"],
)
dt = time.time() - t0
print(f"downloaded openvla-7b -> {path} in {dt:.1f}s")
PY

# --- 4. Smoke test: load model + one forward pass on a dummy image ------------
python - <<'PY'
import os, time, numpy as np, torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

device = "cuda"
dtype  = torch.bfloat16
print(f"loading OpenVLA-7b on {device} ({dtype}) ...")
t0 = time.time()
processor = AutoProcessor.from_pretrained("openvla/openvla-7b", trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=dtype,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).to(device)
model.eval()
print(f"loaded in {time.time()-t0:.1f}s")
print(f"VRAM allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")

# Dummy 224x224 RGB image + LIBERO-Spatial-style prompt
img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
instruction = "pick up the black bowl and place it on the plate"
prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"

inputs = processor(prompt, img).to(device, dtype=dtype)
t0 = time.time()
with torch.no_grad():
    action = model.predict_action(**inputs, unnorm_key="bridge_orig", do_sample=False)
print(f"predict_action: shape={action.shape} dtype={action.dtype} time={1000*(time.time()-t0):.0f}ms")
print(f"action: {action}")
assert action.shape == (7,), f"expected (7,), got {action.shape}"
print("OPENVLA_INFERENCE_OK")
PY

echo "===== $(date -u +%FT%TZ)  LAYER3_DONE ====="
