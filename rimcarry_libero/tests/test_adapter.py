"""Deterministic unit tests and roboeval's mandatory adapter checks. No simulator."""

from importlib import metadata

import numpy as np
from roboeval.registry import load_policy
from roboeval.testing import assert_policy_conforms

from rimcarry import motion, vision
from rimcarry.policy import KEYS, RimCarry, select


def test_conformance():
    assert_policy_conforms(RimCarry, action_dim=7)


def test_entry_point():
    assert metadata.version("cyanseek-rimcarry") == "0.1.0"
    assert load_policy(RimCarry.name) is RimCarry


def test_thin_sensor_boundary():
    requested = []

    class Limited:
        def __getitem__(self, key):
            assert key in KEYS
            requested.append(key)
            return key

        def __iter__(self):
            raise AssertionError("Never enumerate full observations")

    expected = {
        "language",
        "robot0_eef_pos",
        "robot0_eef_quat",
        "robot0_gripper_qpos",
        "agentview_image",
        "robot0_eye_in_hand_image",
    }
    assert set(select(Limited())) == expected
    assert set(requested) == expected and len(requested) == 6


def test_two_camera_roundtrip():
    o = {
        "robot0_eef_pos": np.array([0.021, -0.141, 1.156]),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.013, -0.07]),
    }
    p = np.array([[0.025, -0.153, 0.954], [0.018, -0.158, 0.954], [0.036, -0.170, 0.954]])
    for c in [vision.FRONT, vision.wrist(o)]:
        uv = vision.project(p, c)
        assert np.allclose(vision.lift(uv, 0.954, c), p, rtol=0, atol=1e-10)


def test_no_image_fallback():
    m = RimCarry()
    m.load()
    assert np.array_equal(m.act({"language": "pick up bowl"}), np.array([0] * 6 + [-1]))
    assert m.program is None


def test_missing_dish_and_reset():
    m = RimCarry()
    m.load()
    obs = dict.fromkeys(KEYS)
    obs.update(language="pick up bowl", agentview_image=np.zeros((256, 256, 3), np.uint8))
    for seed in (5, 0):
        m.reset(seed)
        assert not m.finished and m.program is None
        for _ in range(2):
            assert np.array_equal(m.act(obs), np.array([0] * 6 + [-1]))
        assert m.finished


def test_feedback_direction_and_clipping():
    o = {
        "robot0_eef_pos": np.array([-0.214, 0.0, 1.175]),
        "robot0_eef_quat": np.array([1.0, 0.0, 0.0, 0.0]),
    }
    m = motion.Arm(o)
    action = next(m.move("toward", np.array([-0.10, -0.08, 1.15]), 1.0))
    assert action.dtype == np.float32 and action.shape == (7,)
    assert action[0] > 0 and action[1] < 0 and action[2] < 0 and action[-1] == 1
    assert np.max(np.abs(action)) <= 1
    assert np.linalg.norm(action[3:6]) < 1e-5
