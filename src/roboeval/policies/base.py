"""Base class for policy adapters.

Adapter authors implement three methods. The runner does the rest.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Minimal types. We intentionally don't constrain shape — different suites
# expose different observation modalities (image, state, text instruction).
Observation = dict[str, Any]
Action = NDArray[np.floating[Any]]


class Policy(ABC):
    """Stateless protocol for a policy under evaluation.

    Lifecycle:
        __init__(**kwargs)   # cheap, no model load
        load()               # heavy: download/load weights
        for episode in suite:
            reset(seed)
            while not done:
                action = act(obs)
        # destruction is implicit; release GPU mem in __del__ if needed.
    """

    #: Stable identifier surfaced in EvalResult.policy_id.
    name: str = "unnamed-policy"

    #: Pinned revision (HF hash, git sha, package version). REQUIRED.
    revision: str = "unknown"

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @abstractmethod
    def load(self) -> None:
        """Load weights and any heavy resources. Called once before the run."""

    @abstractmethod
    def reset(self, episode_seed: int) -> None:
        """Reset internal state at the start of an episode."""

    @abstractmethod
    def act(self, obs: Observation) -> Action:
        """Return an action for the given observation."""
