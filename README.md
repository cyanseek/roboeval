# roboeval

An evaluation harness for robot policies. Run a policy against a benchmark, get a JSON file back that anyone else can verify.

## Status (April 2026)

This is **v0.0.1**. What that means in plain terms:

- The schema, plugin system, and CLI work.
- Two policies ship: `random` and (next) the OpenVLA-7b adapter.
- Two suites ship: `dummy` (synthetic, for harness tests) and `libero-spatial` (real, 10 tasks, upstream LIBERO).
- The first end-to-end real-benchmark result is checked in: [results/random_libero_spatial.json](results/random_libero_spatial.json) — random policy on LIBERO-Spatial, 10 tasks × 10 episodes, **0.00 success rate**, run on RTX 5090, manifest pinned to git `ba7b1a6`. This is the floor every future policy must beat. Content hash: `sha256:678407f49470dc21e17b721a83ad362c5afacd3e4094577754e77d7893a96467`.
- OpenVLA on LIBERO-Spatial (the real headline number) is the next milestone.

If you want to see the contracts and the floor result, read on.

## What problem this is trying to solve

Right now, if you read three robot-policy papers from the same month, you cannot compare their numbers. Each lab uses a different fork of LIBERO, a different set of tasks, a different success criterion, a different docker image, a different seed, and a different set of unsaid assumptions. People have been pointing this out for years; it has not gotten better.

`lm-eval-harness` solved the analogous problem for language models. There is no equivalent for robotics. That is the gap.

`roboeval` is an attempt at that gap. It is not the only attempt — SimplerEnv, LIBERO, and ManiSkill3 each cover one slice. The bet here is that the missing piece is not another simulator; it is a thin layer on top of all of them that produces a result format anyone can trust.

The whole project rests on three uninteresting commitments:

- One JSON schema for results, versioned, with a strict validator.
- A reproducibility manifest (container digest, pip freeze, GPU, driver, seed, command, git SHA) embedded in every result. No manifest, not a result.
- Policies and suites are plugins discovered through Python entry points. The built-ins ship through the same mechanism third parties will use, so there is no privileged path.

That is the whole design. Everything else is an adapter.

## Install

Requires Python 3.10 or newer.

```bash
git clone https://github.com/ActuallyIR/roboeval
cd roboeval
pip install -e ".[dev]"
pytest
```

## What you can actually do today

```bash
roboeval list policies          # shows: random
roboeval list suites            # shows: dummy
roboeval list metrics

roboeval run \
  --policy random \
  --suite dummy \
  --episodes 5 \
  --seed 0 \
  --out results/smoke.json

roboeval validate results/smoke.json
roboeval hash     results/smoke.json
roboeval schema export --out schema.json
```

That is genuinely all there is to it right now. The point of running it is to confirm the schema and plumbing work end-to-end before there are real adapters to argue about.

## What is on the roadmap

In rough order:

1. **OpenVLA-7b adapter + LIBERO-Spatial suite adapter.** Reproduce the published OpenVLA number within a couple of percentage points. Until that exists, none of the rest matters.
2. **π₀ / π₀.₅, Octo, SmolVLA adapters.**
3. **SimplerEnv (Google Robot subset) and ManiSkill3 (a small set of tasks).**
4. **A static leaderboard site with PR-based submissions.** No database, no accounts, no servers — just JSON files in a repo and a CI job that validates them.

There is no commercial entity behind this. There is no funnel, no waitlist, no signup. If you want to use it without ever talking to me, that is the intended outcome.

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

If you are writing an adapter and want to be sure it behaves, there is a conformance helper:

```python
from roboeval.testing import assert_policy_conforms
from my_pkg.module import MyPolicy

def test_conforms():
    assert_policy_conforms(MyPolicy, action_dim=7)
```

This checks the obvious things: shape, dtype, finiteness, determinism for a fixed seed and observation, and that you actually pinned `name` and `revision`.

## Prior art and credit

- [`lm-eval-harness`](https://github.com/EleutherAI/lm-evaluation-harness) — the model this is shamelessly copying at the API-shape level. They got it right for LMs first.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [SimplerEnv](https://github.com/simpler-env/SimplerEnv), [ManiSkill3](https://github.com/haosulab/ManiSkill) — the simulators and task suites this will wrap. None of them are being reimplemented here. Adapters call upstream code.
- [OpenVLA](https://github.com/openvla/openvla), [openpi](https://github.com/Physical-Intelligence/openpi), [Octo](https://github.com/octo-models/octo), [LeRobot](https://github.com/huggingface/lerobot) — the policies that will land first.

If your project belongs in this list, open an issue.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: wrap upstream, do not rewrite it; the schema is sacred; small adapters preferred over clever ones.

## License

[Apache-2.0](LICENSE).

