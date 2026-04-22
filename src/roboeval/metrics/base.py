"""Metric protocol. Aggregates per-episode records into MetricValue."""

from __future__ import annotations

from abc import ABC, abstractmethod

from roboeval.schema import EpisodeResult, MetricValue


class Metric(ABC):
    name: str = "unnamed-metric"

    @abstractmethod
    def aggregate(self, episodes: list[EpisodeResult]) -> MetricValue: ...
