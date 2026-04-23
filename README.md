# roboeval

A reproducible evaluation harness for robot policies. Run a policy against a benchmark, get a JSON file back that anyone else can verify against your exact pip-freeze, GPU, driver, seed, and git commit.

## Status (April 2026): v0.1.0

Two real, reproducible benchmark results are checked in, both with full reproducibility manifests.

| Policy | Suite | Success rate | Reference | Result file |
|---|---|---|---|---|
| `random` | LIBERO-Spatial | **0/100** | floor | [results/random_libero_spatial.json](results/random_libero_spatial.json) |
| `smolvla` (`HuggingFaceVLA/smolvla_libero`) | LIBERO-Spatial | **79/100** | published ~72% | [results/smolvla_libero_spatial.json](results/smolvla_libero_spatial.json) |

Hardware: Vast.ai RTX 5090 (sm_120 Blackwell), torch 2.11.0+cu128, lerobot 0.1.0, mujoco 3.2.7, robosuite 1.4.1. Seed 0, max_steps 220, `n_action_steps=1` (the SmolVLA paper / leaderboard setting).

To re-verify either result on a fresh machine:

```bash
pip install -e ".[dev]"
roboeval validate results/smolvla_libero_spatial.json   # schema-checks the file
roboeval hash     results/smolvla_libero_spatial.json   # prints the content-addressed SHA-256
```

To re-run from scratch with the exact pinned environment, see [Reproducing the SmolVLA result](#reproducing-the-smolvla-result) below.

## What problem this is trying to solve

Read three robot-policy papers from the same month and you cannot compare their numbers. Each lab uses a different fork of LIBERO, a different set of tasks, a different success criterion, a different docker image, a different seed, and a different set of unsaid assumptions. People have been pointing this out for years; it has not gotten better.

`lm-eval-harness` solved the analogous problem for language models. There is no equivalent for robotics. That is the gap.

`roboeval` is an attempt at that gap. It is not the only attempt — SimplerEnv, LIBERO, and ManiSkill3 each cover one slice. The bet here is that the missing piece is not another simulator; it is a thin layer on top of all of them that produces a result format anyone can trust.

The whole project rests on three commitments:

- One JSON schema for results, versioned, with a strict validator.
- A reproducibility manifest (container digest, pip freeze, GPU, driver, seed, command, git SHA) embedded in every result. **No manifest, not a result.**
- Policies and suites are plugins discovered through Python entry points. The built-ins ship through the same mechanism third parties will use, so there is no privileged path.

That is the whole design. Everything else is an adapter.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/ActuallyIR/roboeval
cd roboeval
pip install -e ".[dev]"
pytest                                # 30 tests, CPU-only, < 2 s
```

This gets you the harness, the random policy, the dummy suite, the CLI, and the conformance helpers — everything needed to validate a result file or build a new adapter. **No GPU required for development.**

For the SmolVLA + LIBERO benchmark stack (heavy: torch + lerobot + mujoco + LIBERO checkout), see [Reproducing the SmolVLA result](#reproducing-the-smolvla-result).

## CLI

```bash
roboeval list policies                   # random, smolvla
roboeval list suites                     # dummy, libero-spatial
roboeval list metrics                    # success_rate, episode_length, action_jerk, action_saturation

roboeval run --policy random --suite dummy --episodes 5 --seed 0 --out results/smoke.json
roboeval validate results/smoke.json     # schema check + manifest required
roboeval hash     results/smoke.json     # content-addressed SHA-256, stable across wallclock
roboeval schema export --out schema.json
```

## Leaderboard

A static HTML leaderboard is generated from `results/*.json`:

```bash
python scripts/build_leaderboard.py     # writes leaderboard.html
```

Open `leaderboard.html` in a browser, or publish the file to GitHub Pages. There is no database and no server; submissions land as PRs that add a JSON file under `results/`.

## Reproducing the SmolVLA result

Two paths.

**Docker (recommended).** A single image pins the LIBERO + lerobot + torch 2.11/cu128 stack used to produce `results/smolvla_libero_spatial.json`. Requires an NVIDIA GPU and the NVIDIA Container Toolkit.

```bash
docker build -f Dockerfile -t roboeval:smolvla .
docker run --rm --gpus all \
  -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
  -v $PWD/results:/workspace/roboeval/results \
  roboeval:smolvla \
  python scripts/run_smolvla_libero_spatial.py \
    --out results/smolvla_libero_spatial.repro.json \
    --episodes-per-task 10 --max-steps 220 --seed 0
```

Wallclock: ~110 min on an RTX 5090.

**Bare metal.** If you already have torch + cuda working on a Blackwell-or-newer GPU, the four shell scripts under `scripts/phase2_layer{1..4}*.sh` run end-to-end. Read them — they are short and they document every pinned version.

## Writing an adapter

A policy is three methods on a class:

```python
from roboeval.policies.base import Policy, Action, Observation

class MyPolicy(Policy):
    name = "my-policy"
    revision = "0.1.0"

    def load(self) -> None: ...
    def reset(self, episode_seed: int) -> None: ...
    def act(self, obs: Observation) -> Action: ...
```

Register it in your own package's `pyproject.toml`:

```toml
[project.entry-points."roboeval.policies"]
my-policy = "my_pkg.module:MyPolicy"
```

After `pip install` of your package, `roboeval list policies` will show it. Suites work the same way under `roboeval.suites`.

For a non-trivial reference, read [`src/roboeval/policies/smolvla.py`](src/roboeval/policies/smolvla.py) — it is the canonical "VLA on LIBERO" template, with notes on every model-specific quirk (normalization stats injection, action-horizon trade-off, gripper convention).

If you are writing an adapter and want to be sure it behaves, there is a conformance helper:

```python
from roboeval.testing import assert_policy_conforms
from my_pkg.module import MyPolicy

def test_conforms():
    assert_policy_conforms(MyPolicy, action_dim=7)
```

This checks the obvious things: shape, dtype, finiteness, determinism for a fixed seed and observation, and that you actually pinned `name` and `revision`.

## Roadmap

In rough order:

1. **More VLAs**: π₀ / π₀.₅, OpenVLA, Octo. Each one validates the adapter pattern generalizes.
2. **More suites**: SimplerEnv (Google Robot subset), ManiSkill3, the rest of LIBERO (Object, Goal, Long).
3. **CI-validated leaderboard**: PR a `results/*.json` file, CI runs `roboeval validate`, the leaderboard regenerates and deploys to Pages.
4. **Cross-machine determinism CI**: same seed, two containers, same content hash modulo manifest.

There is no commercial entity behind this. There is no waitlist, no signup. If you want to use it without ever talking to me, that is the intended outcome.

## Prior art and credit

- [`lm-eval-harness`](https://github.com/EleutherAI/lm-evaluation-harness) — the model this is shamelessly copying at the API-shape level. They got it right for LMs first.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [SimplerEnv](https://github.com/simpler-env/SimplerEnv), [ManiSkill3](https://github.com/haosulab/ManiSkill) — the simulators and task suites this wraps. None of them are reimplemented here. Adapters call upstream code.
- [SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero), [OpenVLA](https://github.com/openvla/openvla), [openpi](https://github.com/Physical-Intelligence/openpi), [Octo](https://github.com/octo-models/octo), [LeRobot](https://github.com/huggingface/lerobot) — the policies that will land first.

If your project belongs in this list, open an issue.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: wrap upstream, do not rewrite it; the schema is sacred; small adapters preferred over clever ones.

## License

[Apache-2.0](LICENSE).

