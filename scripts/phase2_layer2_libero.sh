#!/usr/bin/env bash
# Phase 2, Layer 2: LIBERO install + LIBERO-Spatial env.reset smoke test.
# Assumes Layer 1 succeeded (venv at /workspace/roboeval-env, mujoco+robosuite installed).
# Logs to /workspace/phase2_layer2.log. Look for "LAYER2_DONE" at end.

set -euo pipefail

LOG=/workspace/phase2_layer2.log
exec > >(tee -a "$LOG") 2>&1

echo "===== $(date -u +%FT%TZ)  phase2_layer2 START ====="

source /workspace/roboeval-env/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# --- 1. Clone LIBERO ----------------------------------------------------------
cd /workspace
if [ ! -d LIBERO ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git
fi
cd LIBERO
git rev-parse HEAD
echo "--- LIBERO cloned ---"

# --- 2. Install LIBERO + its deps ---------------------------------------------
# LIBERO's setup.py pulls some deps that conflict; we install permissively
# and then pin the versions Layer 1 already validated.
pip install --quiet -e . || {
  echo "!!! LIBERO pip install -e . failed; trying with --no-deps + manual deps"
  pip install --quiet -e . --no-deps
  pip install --quiet \
    "bddl" "easydict" "hydra-core" "thop" "future" \
    "matplotlib" "opencv-python" "imageio[ffmpeg]" "h5py" \
    "cloudpickle" "transformers" "tqdm" "termcolor" "wandb"
}
echo "--- LIBERO installed ---"

# Make sure we still have the validated mujoco/robosuite versions.
pip install --quiet "mujoco>=3.2,<3.3" "robosuite==1.4.1" "numpy<2.0"
python -c "import mujoco, robosuite, libero; print('versions:', mujoco.__version__, robosuite.__version__, libero.__file__)"

# --- 3. LIBERO benchmark sanity ----------------------------------------------
python - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from libero.libero import benchmark, get_libero_path

bench_dict = benchmark.get_benchmark_dict()
print("available benchmarks:", list(bench_dict.keys()))

bm = bench_dict["libero_spatial"]()
print(f"libero_spatial tasks: {bm.n_tasks}")
for i in range(min(3, bm.n_tasks)):
    t = bm.get_task(i)
    print(f"  [{i}] name={t.name!r} lang={t.language!r}")

print("bddl_files dir:", get_libero_path("bddl_files"))
print("init_states dir:", get_libero_path("init_states"))
PY

# --- 4. The actual moment of truth: env.reset on libero_spatial task 0 -------
python - <<'PY'
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

bm = benchmark.get_benchmark_dict()["libero_spatial"]()
task = bm.get_task(0)
task_bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print(f"task: {task.name}")
print(f"bddl: {task_bddl}")

env_args = {
    "bddl_file_name": task_bddl,
    "camera_heights": 128,
    "camera_widths": 128,
}
env = OffScreenRenderEnv(**env_args)
env.seed(0)
obs = env.reset()
print("obs keys:", sorted(obs.keys())[:10])
print("agentview_image:", obs["agentview_image"].shape, obs["agentview_image"].dtype)
print("robot0_eef_pos:", obs["robot0_eef_pos"])

# Step a few zero actions to confirm step loop works.
action_dim = env.action_dim if hasattr(env, "action_dim") else 7
print("action_dim:", action_dim)
for _ in range(5):
    obs, reward, done, info = env.step(np.zeros(action_dim))
print("step loop OK; final reward:", reward, "done:", done)
env.close()
PY

echo "===== $(date -u +%FT%TZ)  LAYER2_DONE ====="
