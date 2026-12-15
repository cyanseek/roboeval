"""RimCarry, a visual baseline for all ten LIBERO-Spatial instructions."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from roboeval.policies.base import Policy

from . import motion, transfer, vision

KEYS = (
    "agentview_image",
    "robot0_eye_in_hand_image",
    "language",
    "robot0_eef_pos",
    "robot0_eef_quat",
    "robot0_gripper_qpos",
)


def revision():
    h = hashlib.sha256()
    for f in ("motion.py", "policy.py", "transfer.py", "vision.py"):
        h.update(
            f.encode() + b"\0" + Path(__file__).with_name(f).read_text(encoding="utf-8").encode()
        )
    return h.hexdigest()


def select(obs):
    # Never forward the other raw LIBERO fields to the controller.
    return {name: obs[name] for name in KEYS}


class RimCarry(Policy):
    name = "cyanseek-rimcarry"
    revision = revision()

    def load(self):
        cv2.setNumThreads(1)
        self.reset(0)

    def reset(self, episode_seed):
        self.program = None
        self.finished = False

    def act(self, obs):
        # Missing sensors or a finished plan produce a neutral, open-hand action.
        wait = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        if self.finished:
            return wait
        try:
            packet = select(obs)
        except KeyError:
            return wait
        try:
            if self.program is None:
                self.program = transfer.run(motion.Arm(packet))
                action = next(self.program)
            else:
                action = self.program.send(packet)
        except (StopIteration, vision.DetectionError):
            self.finished = True
            return wait
        if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
            raise ValueError("Out-of-range action")
        return action
