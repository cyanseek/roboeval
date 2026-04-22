"""Standard metrics shipped with core.

Per-episode scalars expected in EpisodeResult.metrics:
    'jerk_l2'          : sum_t || a_t - a_{t-1} ||_2  (set by runner)
    'action_sat_frac'  : fraction of action components within 1e-3 of [low, high]
"""

from __future__ import annotations

import math

from roboeval.metrics.base import Metric
from roboeval.schema import EpisodeResult, MetricValue


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


class SuccessRate(Metric):
    name = "success_rate"

    def aggregate(self, episodes: list[EpisodeResult]) -> MetricValue:
        if not episodes:
            return MetricValue(name=self.name, value=math.nan, unit="fraction")
        rate = sum(1 for e in episodes if e.success) / len(episodes)
        return MetricValue(name=self.name, value=rate, unit="fraction", higher_is_better=True)


class EpisodeLength(Metric):
    name = "episode_length"

    def aggregate(self, episodes: list[EpisodeResult]) -> MetricValue:
        return MetricValue(
            name=self.name,
            value=_mean([float(e.steps) for e in episodes]),
            unit="steps",
            higher_is_better=False,
        )


class ActionJerk(Metric):
    name = "action_jerk"

    def aggregate(self, episodes: list[EpisodeResult]) -> MetricValue:
        return MetricValue(
            name=self.name,
            value=_mean([e.metrics.get("jerk_l2", math.nan) for e in episodes]),
            unit="L2",
            higher_is_better=False,
        )


class ActionSaturation(Metric):
    name = "action_saturation"

    def aggregate(self, episodes: list[EpisodeResult]) -> MetricValue:
        return MetricValue(
            name=self.name,
            value=_mean([e.metrics.get("action_sat_frac", math.nan) for e in episodes]),
            unit="fraction",
            higher_is_better=False,
        )
