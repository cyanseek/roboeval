"""Pose feedback primitives for the Panda OSC controller."""

from math import pi

import numpy as np
from scipy.spatial.transform import Rotation


class Arm:
    def __init__(self, obs):
        self.obs = obs
        self.mode = "initial"
        self.count = 0
        self.note = {}

    @property
    def tip(self):
        return self.obs["robot0_eef_pos"]

    def move(
        self, mode, point, grip, speed=0.034, margin=0.004, settle=2, minimum=0, limit=35, yaw=0.0
    ):
        self.mode = mode
        goal = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", pi)
        hits = 0
        for i in range(limit):
            delta = np.array(point) - self.tip
            distance = np.linalg.norm(delta)
            current = Rotation.from_quat(self.obs["robot0_eef_quat"])
            error = (goal * current.inv()).as_rotvec()
            hits = hits + 1 if distance < margin and np.linalg.norm(error) < 0.04 else 0
            if i >= minimum and hits > settle:
                return
            offset = delta * min(1.6, speed / max(distance, 1e-6)) / 0.05
            twist = error * 2.7
            self.count += 1
            self.obs = yield np.clip(np.r_[offset, twist, grip], -1.0, 1.0).astype(np.float32)
