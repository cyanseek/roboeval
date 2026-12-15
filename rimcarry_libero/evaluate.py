"""Run the original roboeval suite and retain the allowed input digests and actions."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import monotonic

import numpy as np
from roboeval.hashing import content_hash
from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.runner import run_eval
from roboeval.schema import EvalResult
from roboeval.suites.libero_spatial import LiberoSpatialSuite

from rimcarry.policy import RimCarry, select


def digest(sensors):
    h = sha256()
    for key, val in sensors.items():
        a = np.asarray(val)
        h.update(repr((key, str(a.dtype), a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


class RecordedRimCarry(RimCarry):
    """Only adds a transcript of the same sensor subset consumed by the policy."""

    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.record = None
        self.count = 0

    def reset(self, episode_seed):
        self.flush()
        super().reset(episode_seed)
        self.record = []

    def act(self, obs):
        state = digest(select(obs))
        action = super().act(obs)
        self.record.append([state, action.tolist()])
        return action

    def flush(self):
        if self.record:
            filename = self.folder / f"episode-{self.count:03d}.json"
            with filename.open("x", encoding="ascii", newline="\n") as f:
                f.write(json.dumps(self.record, separators=(",", ":")) + "\n")
            self.count += 1
            self.record = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if args.out.exists() or args.out.is_absolute() or ".." in args.out.parts:
        raise ValueError("Use a fresh relative path")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    trace = args.out.with_suffix(".episodes")
    trace.mkdir()
    policy = RecordedRimCarry(trace)
    suite = LiberoSpatialSuite(episodes_per_task=10, max_steps=220)
    start = monotonic()
    try:
        result = run_eval(
            policy=policy,
            suite=suite,
            metrics=[SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()],
            seed=0,
            command="python evaluate.py " + " ".join(sys.argv[1:]),
            n_episodes=100,
        )
    finally:
        policy.flush()
        suite.close()
    assert policy.count == len(result.episodes) == 100
    result.tags.update(
        {
            "policy_type": "analytic RGB controller",
            "roboeval": "6e9d9daf1526ff344b3742b935fde167faeffb13",
            "libero": "8f1084e3132a39270c3a13ebe37270a43ece2a01",
            "development": "public tasks, canonical initial states with indices >=10",
            "inputs": "two color cameras, instruction, EEF pose, gripper proprioception",
        }
    )
    assert len(result.manifest.pip_freeze) > 35 and result.manifest.git_commit
    raw = result.model_dump_json(indent=2) + "\n"
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        f.write(raw)
    parsed = EvalResult.model_validate_json(args.out.read_bytes())
    assert content_hash(parsed) == content_hash(result)
    print(
        "episodes",
        len(result.episodes),
        "success",
        sum(v.success for v in result.episodes),
        "seconds",
        round(monotonic() - start, 3),
        "hash",
        content_hash(parsed),
    )


if __name__ == "__main__":
    main()
