# RimCarry

A hand-engineered visual controller for the ten public LIBERO-Spatial instructions in [roboeval](https://github.com/sim-too-real/roboeval/tree/6e9d9daf1526ff344b3742b935fde167faeffb13). It runs on a CPU. There is no training, model download, demonstration dataset or network inference.

## What the score covers

One call to upstream `run_eval` with top-level seed 0. The unmodified `LiberoSpatialSuite` supplies the first ten canonical starts of each task, sets the per-episode seed, warms up for ten steps and limits control to 220 steps. The primary metric counts the first terminal success in each episode. It can be reached with the gripper still closed. See the separate release check below.

The controller was developed for these tasks, using public camera specifications, knowledge of the task layouts and additional starts from indices 10–49. The scored initial states 0–9 were held out of development. The result is scoped to the 100-episode roboeval protocol. It does not measure generalization to new instructions or layouts, learned VLA capabilities, the usual 500-trial evaluation or real-world transfer.

The [supplementary 500-episode evaluation](supplement) covers all 50 canonical starts per task with the same controller. Its tables distinguish the 300 additional held-out starts, the 100 original starts and the 100 development starts. The supplement includes a standard-library verifier and the release checks for every episode. The 100-episode submission is unchanged.

## What reaches the controller

`rimcarry/policy.py` passes just six fields to the planner. They are the instruction, two color images (agent and wrist, 256 × 256), end-effector position and quaternion, and gripper joint positions. The suite provides richer observations. No object coordinates, contact labels, reward, episode identifiers, seed, task index, depth, segmentation channel or simulator handle are used for control. Reset discards the episode seed. The gripper widths are also used to check release.

1. In the agent view, detect the red ring on the plate and separate speckled dark bowls from the smoother ceramic ramekin. Use the instruction and known spatial relations to select a bowl. The camera calibration and approximate support heights are fixed.
2. Move the wrist to inspect that bowl. Refine the rim location and height by robustly fitting a projected circle of known radius. Fall back to the front-view estimate when the fit is unreliable.
3. Grip one side of the rim with pose feedback. A narrower, angled grip leaves room for the drawer front or a neighboring ramekin. When leaving a high shelf, clear its edge, then decrease height during the carry.
4. Lower the bowl towards the measured plate location, release and retreat. Missing foreground at the start results in a neutral open-hand command. The main limitations are palette changes, occlusion and violations of the assumed geometry.

## Reproduce

Use Linux x86-64 with Python 3.12, EGL, libGL and Mesa software rendering. The reference host used Python 3.12.3. Start at the root of this policy commit in a clean checkout with LF line endings. Choose a new directory for the virtual environment, wheels, LIBERO and configuration. Only use trusted upstream simulator files. The suite loads the upstream initial-state tensors with PyTorch.

```bash
set -eu
work=$(mktemp -d)
python3.12 -m venv "$work/env"
. "$work/env/bin/activate"
export LIBERO_ROOT="$work/LIBERO" LIBERO_CONFIG_PATH="$work/settings"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
git -C "$LIBERO_ROOT" checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
python -m pip install -r rimcarry_libero/requirements.txt
python -m pip wheel --no-deps -w "$work/wheels" . ./rimcarry_libero
python -m pip install --no-index --find-links "$work/wheels" roboeval==0.1.0 cyanseek-rimcarry==0.1.0
python -m pip check
cd rimcarry_libero
. ./setup.sh
python -m pytest -q -p no:cacheprovider tests
roboeval list policies
python evaluate.py --out results/rimcarry_libero_spatial.json
roboeval validate results/rimcarry_libero_spatial.json
roboeval hash results/rimcarry_libero_spatial.json
```

The parent project in this branch retains its evaluation code at `6e9d9da`. The setup script checks all 1,116 LIBERO files and the installed 19 Python modules of roboeval by content. Use a fresh checkout and put any caches outside the LIBERO directory. The policy revision hashes the four controller source files. The manifest records the checkout commit, installed distributions, command and host metadata through the original harness. A GPU listed in the host inventory is not used by this setup.

## Replay and release

`evaluate.py` saves one official-format result JSON and a neighboring directory of per-step sensor digests and float32 actions. Only the JSON belongs in the upstream results folder. Keep the neighboring directory for verification.

```bash
python replay.py results/rimcarry_libero_spatial.json --out checks --follow --film 0 40 90
```

This verifies the schema, metrics and per-episode costs, re-creates each scene, and invokes the registered policy again with only the six fields. It requires **exact** agreement on every observation digest, action and stopping step. Pixel hashes can differ between machines and rendering stacks. Compare runs in the same environment.

With `--follow`, the verifier also continues the simulation for 60 steps after each successful episode. It records a retention pass only if all of the final 20 steps satisfy the upstream success predicate with a finger opening over 65 mm and end-effector height above 1.005 m. The verifier writes this separate diagnostic to `checks/summary.json`. No additional action or outcome is included in the benchmark score. `--film` optionally saves both native camera views for selected zero-based episode numbers.

The controller is provided under the [Apache License 2.0](../LICENSE). LIBERO and other dependencies retain their own terms.
