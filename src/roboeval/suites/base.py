"""Suite adapters yield episodes. The runner drives them."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

Observation = dict[str, Any]
Action = NDArray[np.floating[Any]]


@dataclass
class EpisodeSpec:
    """Description of one episode, yielded by Suite.iter_episodes()."""

    episode_id: str
    task: str
    seed: int


@dataclass
class StepResult:
    obs: Observation
    reward: float
    done: bool
    success: bool
    info: dict[str, Any]


class Suite(ABC):
    """Stateless protocol for a benchmark suite."""

    #: Stable identifier, e.g. 'libero-spatial'.
    name: str = "unnamed-suite"

    #: Pinned revision (suite version / git sha). REQUIRED.
    revision: str = "unknown"

    #: Action dimensionality the suite expects from the policy.
    action_dim: int = 7

    #: Maximum steps per episode (suite-defined).
    max_steps: int = 200

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    @abstractmethod
    def iter_episodes(self, seed: int, n: int | None = None) -> Iterator[EpisodeSpec]:
        """Yield episode specs. The top-level seed deterministically derives them."""

    @abstractmethod
    def reset(self, spec: EpisodeSpec) -> Observation:
        """Reset the underlying environment for the given episode."""

    @abstractmethod
    def step(self, action: Action) -> StepResult:
        """Advance one step."""

    def close(self) -> None:
        """Release resources. Default no-op."""
        return None
