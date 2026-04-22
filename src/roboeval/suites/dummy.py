"""Trivial in-memory suite for smoke testing the harness end-to-end.

Behaviour: each episode lasts up to `max_steps`. A 7-dim action is expected.
"Success" = the L2 norm of the cumulative action is within a target band.
This is enough to exercise every code path without any external dependency.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from roboeval import __version__
from roboeval.suites.base import Action, EpisodeSpec, Observation, StepResult, Suite


class DummySuite(Suite):
    name = "dummy"
    revision = __version__
    action_dim = 7

    def __init__(self, max_steps: int = 20, target_norm: float = 5.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_steps = max_steps
        self.target_norm = target_norm
        self._step_idx: int = 0
        self._cum_action: np.ndarray = np.zeros(self.action_dim, dtype=np.float32)

    def iter_episodes(self, seed: int, n: int | None = None) -> Iterator[EpisodeSpec]:
        n = n if n is not None else 5
        for i in range(n):
            yield EpisodeSpec(
                episode_id=f"dummy-{i:04d}",
                task="reach-cumnorm",
                seed=seed + i,
            )

    def reset(self, spec: EpisodeSpec) -> Observation:
        self._step_idx = 0
        self._cum_action = np.zeros(self.action_dim, dtype=np.float32)
        return {"step": 0, "cum_norm": 0.0}

    def step(self, action: Action) -> StepResult:
        self._step_idx += 1
        self._cum_action += np.asarray(action, dtype=np.float32)
        cum_norm = float(np.linalg.norm(self._cum_action))
        done = self._step_idx >= self.max_steps
        # Success band: ended near target norm.
        success = done and abs(cum_norm - self.target_norm) < 1.0
        return StepResult(
            obs={"step": self._step_idx, "cum_norm": cum_norm},
            reward=-abs(cum_norm - self.target_norm),
            done=done,
            success=success,
            info={"cum_norm": cum_norm},
        )
