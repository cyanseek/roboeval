"""Trivial random policy used as the floor baseline and for smoke tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from roboeval import __version__
from roboeval.policies.base import Action, Observation, Policy


class RandomPolicy(Policy):
    name = "random"
    revision = __version__

    def __init__(
        self, action_dim: int = 7, low: float = -1.0, high: float = 1.0, **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.action_dim = action_dim
        self.low = low
        self.high = high
        self._rng: np.random.Generator | None = None

    def load(self) -> None:
        # Nothing to load.
        return None

    def reset(self, episode_seed: int) -> None:
        self._rng = np.random.default_rng(episode_seed)

    def act(self, obs: Observation) -> Action:
        assert self._rng is not None, "reset() must be called before act()"
        return self._rng.uniform(self.low, self.high, size=self.action_dim).astype(np.float32)
