#!/usr/bin/env bash
# Phase 2, Layer 1: system deps + Python venv on /workspace + MuJoCo + robosuite smoke test.
# Idempotent: safe to re-run. Logs everything to /workspace/phase2_layer1.log.
# Stops at the first error (set -e). If you see "LAYER1_DONE" at the end, success.

set -euo pipefail

LOG=/workspace/phase2_layer1.log
exec > >(tee -a "$LOG") 2>&1

echo "===== $(date -u +%FT%TZ)  phase2_layer1_setup START ====="

# --- 1. System deps for headless MuJoCo rendering -----------------------------
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  git wget curl ca-certificates build-essential pkg-config \
  python3-venv python3-dev \
  libgl1 libglib2.0-0 libegl1 libgles2 \
  libosmesa6-dev libglfw3 libglew-dev \
  patchelf ffmpeg tmux

echo "--- system deps installed ---"

# --- 2. Python venv on persistent volume --------------------------------------
if [ ! -d /workspace/roboeval-env ]; then
  python3 -m venv /workspace/roboeval-env
fi
# shellcheck disable=SC1091
source /workspace/roboeval-env/bin/activate
python -m pip install --upgrade --quiet pip wheel setuptools

# Pin headless GL backend for every shell that activates this venv.
grep -q 'MUJOCO_GL=egl' ~/.bashrc || cat >> ~/.bashrc <<'EOF'
# roboeval Phase 2 env
source /workspace/roboeval-env/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HOME=/workspace/hf-cache
export TRANSFORMERS_CACHE=/workspace/hf-cache
EOF
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

echo "--- venv ready: $(python --version), $(which python) ---"

# --- 3. MuJoCo smoke test -----------------------------------------------------
pip install --quiet "mujoco>=3.2,<3.3" "numpy<2.0"
python - <<'PY'
import mujoco
m = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><geom type="box" size="1 1 1"/></worldbody></mujoco>'
)
d = mujoco.MjData(m)
mujoco.mj_step(m, d)
print(f"mujoco {mujoco.__version__} mj_step OK")
PY

# --- 4. robosuite smoke test (the real headless-rendering moment of truth) ----
pip install --quiet "robosuite==1.4.1"
python - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import robosuite as suite
env = suite.make(
    env_name="Lift",
    robots="Panda",
    has_renderer=False,
    has_offscreen_renderer=True,
    use_camera_obs=True,
    camera_names="agentview",
    camera_heights=128,
    camera_widths=128,
    control_freq=20,
)
obs = env.reset()
img = obs["agentview_image"]
assert img.shape == (128, 128, 3), img.shape
print(f"robosuite OK: agentview_image={img.shape}, dtype={img.dtype}")
env.close()
PY

echo "===== $(date -u +%FT%TZ)  LAYER1_DONE ====="
