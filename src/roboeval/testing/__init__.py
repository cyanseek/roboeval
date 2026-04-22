"""Conformance helpers — the canonical contract every adapter must satisfy.

Adapter authors should add ONE pytest in their own package:

    from roboeval.testing.conformance import assert_policy_conforms
    from my_pkg import MyPolicy

    def test_conformance():
        assert_policy_conforms(MyPolicy, action_dim=7)

If that test passes, your adapter is roboeval-compatible. The leaderboard
will not accept results from adapters that don't ship this test.
"""

from __future__ import annotations

import numpy as np

from roboeval.policies.base import Policy
from roboeval.suites.base import Suite


def assert_policy_conforms(cls: type[Policy], *, action_dim: int = 7) -> None:
    """Verify a Policy subclass satisfies the harness contract."""

    assert issubclass(cls, Policy), f"{cls!r} must subclass roboeval.policies.base.Policy"

    inst = cls()
    assert isinstance(inst.name, str) and inst.name and inst.name != "unnamed-policy", (
        f"{cls.__name__}.name must be a stable, non-empty identifier"
    )
    assert isinstance(inst.revision, str) and inst.revision and inst.revision != "unknown", (
        f"{cls.__name__}.revision must be pinned (HF hash, git sha, package version)"
    )

    inst.load()
    inst.reset(episode_seed=0)
    obs: dict[str, object] = {"observation": np.zeros(1, dtype=np.float32)}
    action = inst.act(obs)
    assert isinstance(action, np.ndarray), f"act() must return numpy.ndarray, got {type(action)!r}"
    assert action.ndim == 1, f"act() must return a 1-D action, got shape {action.shape}"
    assert action.shape[0] == action_dim, (
        f"act() returned action_dim={action.shape[0]}, expected {action_dim}"
    )
    assert np.issubdtype(action.dtype, np.floating), (
        f"action dtype must be a float subtype, got {action.dtype}"
    )
    assert np.all(np.isfinite(action)), "act() returned non-finite values"

    # Determinism on identical seed: policy must reproduce the same first action
    # given the same observation. (Stochastic policies should seed an internal RNG.)
    inst.reset(episode_seed=0)
    action_again = inst.act(obs)
    assert np.allclose(action, action_again), (
        f"{cls.__name__} is not deterministic for fixed seed + obs. "
        "Seed all internal RNGs from episode_seed."
    )


def assert_suite_conforms(cls: type[Suite], *, max_specs: int = 3) -> None:
    """Verify a Suite subclass satisfies the harness contract."""

    assert issubclass(cls, Suite), f"{cls!r} must subclass roboeval.suites.base.Suite"

    inst = cls()
    assert isinstance(inst.name, str) and inst.name and inst.name != "unnamed-suite"
    assert isinstance(inst.revision, str) and inst.revision and inst.revision != "unknown"
    assert inst.action_dim > 0, "action_dim must be positive"
    assert inst.max_steps > 0, "max_steps must be positive"

    specs = list(inst.iter_episodes(seed=0, n=max_specs))
    assert len(specs) == max_specs, (
        f"iter_episodes(n={max_specs}) yielded {len(specs)} specs"
    )
    seen_ids: set[str] = set()
    for spec in specs:
        assert spec.episode_id and spec.episode_id not in seen_ids, (
            f"episode_id must be unique and non-empty (duplicate: {spec.episode_id!r})"
        )
        seen_ids.add(spec.episode_id)
        assert spec.task, "task must be non-empty"

    obs = inst.reset(specs[0])
    assert isinstance(obs, dict), f"reset() must return a dict observation, got {type(obs)!r}"

    action = np.zeros(inst.action_dim, dtype=np.float32)
    res = inst.step(action)
    assert isinstance(res.obs, dict)
    assert isinstance(res.reward, float)
    assert isinstance(res.done, bool)
    assert isinstance(res.success, bool)
    assert isinstance(res.info, dict)

    inst.close()
