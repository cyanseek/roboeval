"""Determinism is the entire promise of a reproducibility harness. If the
same seed produces different episodes on the same machine, no result from
this tool means anything. So we lock it down."""

from __future__ import annotations

import json

from roboeval.hashing import content_hash
from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.policies.random_policy import RandomPolicy
from roboeval.runner import run_eval
from roboeval.suites.dummy import DummySuite


def _run(seed: int, n: int = 3) -> object:
    return run_eval(
        policy=RandomPolicy(action_dim=DummySuite.action_dim),
        suite=DummySuite(max_steps=8),
        metrics=[SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()],
        seed=seed,
        command="pytest",
        n_episodes=n,
    )


def test_same_seed_identical_episodes_bytes() -> None:
    a = _run(seed=2026)
    b = _run(seed=2026)

    aj = json.loads(a.model_dump_json())
    bj = json.loads(b.model_dump_json())

    # Strip volatile fields the hash also strips.
    for d in (aj, bj):
        for k in ("started_at", "finished_at", "wallclock_s"):
            d.pop(k, None)
        for ep in d["episodes"]:
            ep.pop("duration_s", None)
        # Manifest pip_freeze is identical within one process but is fine to keep.

    assert aj["episodes"] == bj["episodes"], (
        "Same seed must produce byte-identical episode records "
        "(after stripping wallclock fields)."
    )
    assert aj["metrics"] == bj["metrics"]


def test_same_seed_same_content_hash_different_seed_differs() -> None:
    h_same_a = content_hash(_run(seed=7))
    h_same_b = content_hash(_run(seed=7))
    h_other = content_hash(_run(seed=8))
    assert h_same_a == h_same_b
    assert h_same_a != h_other


def test_episode_count_is_exact() -> None:
    r = _run(seed=0, n=4)
    assert len(r.episodes) == 4
    # Every episode took at least 1 step.
    assert all(ep.steps >= 1 for ep in r.episodes)
