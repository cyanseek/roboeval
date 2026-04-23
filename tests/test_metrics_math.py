"""Unit tests for the math inside standard metrics + the runner's per-step
jerk / saturation accounting. These are pure-function checks: handcrafted
episodes go in, exact numbers come out.

The point: when someone reports a number from roboeval, they should be able
to point at these tests as proof that the aggregation isn't doing anything
surprising behind the scenes."""

from __future__ import annotations

import math

import numpy as np
import pytest

from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.runner import _saturation_frac
from roboeval.schema import EpisodeResult


def _ep(success: bool, steps: int, jerk: float = 0.0, sat: float = 0.0) -> EpisodeResult:
    return EpisodeResult(
        episode_id=f"e{steps}-{int(success)}",
        task="t",
        seed=0,
        success=success,
        steps=steps,
        duration_s=0.0,
        metrics={"jerk_l2": jerk, "action_sat_frac": sat},
    )


def test_success_rate_exact() -> None:
    eps = [_ep(True, 10), _ep(False, 10), _ep(True, 10), _ep(True, 10)]
    out = SuccessRate().aggregate(eps)
    assert out.name == "success_rate"
    assert out.unit == "fraction"
    assert out.higher_is_better is True
    assert out.value == pytest.approx(0.75)


def test_success_rate_empty_is_nan() -> None:
    out = SuccessRate().aggregate([])
    assert math.isnan(out.value)


def test_episode_length_mean() -> None:
    eps = [_ep(False, 5), _ep(False, 15), _ep(False, 10)]
    out = EpisodeLength().aggregate(eps)
    assert out.value == pytest.approx(10.0)
    assert out.higher_is_better is False


def test_action_jerk_mean() -> None:
    eps = [_ep(False, 1, jerk=1.0), _ep(False, 1, jerk=3.0)]
    out = ActionJerk().aggregate(eps)
    assert out.value == pytest.approx(2.0)
    assert out.higher_is_better is False


def test_action_saturation_mean() -> None:
    eps = [_ep(False, 1, sat=0.0), _ep(False, 1, sat=1.0), _ep(False, 1, sat=0.5)]
    out = ActionSaturation().aggregate(eps)
    assert out.value == pytest.approx(0.5)


def test_saturation_frac_boundaries() -> None:
    # All 7 dims at +1 -> fully saturated.
    a = np.ones(7, dtype=np.float32)
    assert _saturation_frac(a, -1.0, 1.0) == pytest.approx(1.0)

    # All 7 at -1 -> also fully saturated.
    a = -np.ones(7, dtype=np.float32)
    assert _saturation_frac(a, -1.0, 1.0) == pytest.approx(1.0)

    # Mixed: 3 saturated, 4 in interior.
    a = np.array([1.0, 1.0, -1.0, 0.0, 0.5, -0.2, 0.1], dtype=np.float32)
    assert _saturation_frac(a, -1.0, 1.0) == pytest.approx(3 / 7)

    # Just outside the tolerance -> not saturated.
    a = np.full(4, 0.99, dtype=np.float32)  # 1e-3 tol; 0.99 is well inside
    assert _saturation_frac(a, -1.0, 1.0) == pytest.approx(0.0)
