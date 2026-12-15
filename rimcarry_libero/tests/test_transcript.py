"""Local trace validation. The fixtures have no simulator or score file."""

from types import SimpleNamespace

import numpy as np
import pytest

from evaluate import digest
from replay import compare_actions, held


def test_sensor_hash_covers_names_shapes_and_values():
    data = np.array([1, 2], dtype=np.uint8)
    h = digest({"example": data})
    assert digest({"example": data.copy()}) == h
    assert digest({"example": data[::-1]}) != h
    assert digest({"example": data[None]}) != h
    assert digest({"example": data.view("i1")}) != h
    assert digest({"different": data}) != h


def test_runner_streaming_and_modified_action():
    rows = [("", [0, 0, 0, 0, 0, 0, -1])] * 145
    sat = 0.0
    for _ in rows:
        sat += 1 / 7
    example = SimpleNamespace(
        steps=len(rows), metrics={"jerk_l2": 0.0, "action_sat_frac": sat / len(rows)}
    )
    compare_actions(example, rows)
    rows[-1] = ("", [0, 0, 0, 0, 0, 0, 1])
    with pytest.raises(AssertionError):
        compare_actions(example, rows)


def test_release_requires_the_entire_final_window():
    ok = {"success": True, "width_m": 0.07, "height_m": 1.04}
    assert held([ok] * 20)
    assert not held([ok] * 19)
    for field in ({"success": False}, {"width_m": 0.065}, {"height_m": 1.005}):
        bad = {**ok, **field}
        assert not held([bad] + [ok] * 19)
        assert held([bad] + [ok] * 20)
