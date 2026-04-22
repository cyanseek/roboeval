"""Plugin discovery via Python entry points.

Third-party adapters register themselves under one of these groups:
    roboeval.policies   -> subclass of roboeval.policies.base.Policy
    roboeval.suites     -> subclass of roboeval.suites.base.Suite
    roboeval.metrics    -> subclass of roboeval.metrics.base.Metric

`load_*` functions return the *class*, not an instance. Construction is
deferred so adapters can validate their own kwargs.
"""

from __future__ import annotations

import importlib.metadata as md
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from roboeval.metrics.base import Metric
    from roboeval.policies.base import Policy
    from roboeval.suites.base import Suite


def _entries(group: str) -> dict[str, md.EntryPoint]:
    return {ep.name: ep for ep in md.entry_points(group=group)}


def list_policies() -> list[str]:
    return sorted(_entries("roboeval.policies").keys())


def list_suites() -> list[str]:
    return sorted(_entries("roboeval.suites").keys())


def list_metrics() -> list[str]:
    return sorted(_entries("roboeval.metrics").keys())


def load_policy(name: str) -> type[Policy]:
    eps = _entries("roboeval.policies")
    if name not in eps:
        raise KeyError(f"Unknown policy '{name}'. Known: {list_policies()}")
    return eps[name].load()  # type: ignore[no-any-return]


def load_suite(name: str) -> type[Suite]:
    eps = _entries("roboeval.suites")
    if name not in eps:
        raise KeyError(f"Unknown suite '{name}'. Known: {list_suites()}")
    return eps[name].load()  # type: ignore[no-any-return]


def load_metric(name: str) -> type[Metric]:
    eps = _entries("roboeval.metrics")
    if name not in eps:
        raise KeyError(f"Unknown metric '{name}'. Known: {list_metrics()}")
    return eps[name].load()  # type: ignore[no-any-return]
