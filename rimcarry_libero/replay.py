"""Replay all 100 episodes. Verify the trace, then optionally test stable release."""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from roboeval.hashing import content_hash
from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.registry import load_policy
from roboeval.schema import EvalResult
from roboeval.suites.libero_spatial import LiberoSpatialSuite

from evaluate import digest
from rimcarry.policy import RimCarry, select


def record(path, obj):
    with path.open("x", encoding="ascii", newline="\n") as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def compare_actions(episode, rows):
    assert episode.steps == len(rows) and 1 <= episode.steps <= 220
    a = np.asarray([row[1] for row in rows], np.float32)
    assert a.shape == (len(rows), 7)
    assert np.isfinite(a).all() and np.abs(a).max() <= 1.0
    # Match the runner's streaming accumulation order. Python 3.12's
    # built-in sum() can round differently on repeated fractions.
    jerk = 0.0
    for z in np.diff(a, axis=0):
        jerk += float(np.linalg.norm(z))
    sat = np.logical_or(np.abs(a + 1) < 1e-3, np.abs(a - 1) < 1e-3)
    saturation = 0.0
    for row in sat:
        saturation += float(row.mean())
    expected = {
        "jerk_l2": jerk,
        "action_sat_frac": saturation / len(rows),
    }
    assert expected == episode.metrics


def check_result(path, suite):
    result = EvalResult.model_validate_json(path.read_bytes())
    assert result.policy_id == RimCarry.name and result.policy_revision == RimCarry.revision
    assert result.suite_id == suite.name and result.suite_revision == suite.revision
    assert result.manifest.seed == 0 and result.manifest.git_commit
    assert len(result.episodes) == 100
    assert [
        m.aggregate(result.episodes)
        for m in (SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation())
    ] == result.metrics
    return result


def save_frame(folder, packet, step):
    if folder is not None:
        img = np.hstack(
            [packet[k][::-1, :, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image")]
        )
        assert img.dtype == np.uint8 and img.shape == (256, 512, 3)
        assert cv2.imwrite(str(folder / f"{step:03d}.png"), img)


def release_state(result):
    obs = result.obs
    return {
        "success": bool(result.success),
        "width_m": float(np.abs(obs["robot0_gripper_qpos"]).sum()),
        "height_m": float(obs["robot0_eef_pos"][2]),
    }


def held(tail):
    return len(tail) >= 20 and all(
        s["success"] and s["width_m"] > 0.065 and s["height_m"] > 1.005 for s in tail[-20:]
    )


def run(suite, policy, spec, episode, path, follow, folder=None):
    assert (episode.episode_id, episode.task, episode.seed) == (
        spec.episode_id,
        spec.task,
        spec.seed,
    )
    data = path.read_bytes()
    rows = json.loads(data)
    compare_actions(episode, rows)
    obs = suite.reset(spec)
    policy.reset(spec.seed)
    for i, (sensor_hash, commands) in enumerate(rows):
        packet = select(obs)
        save_frame(folder, packet, i)
        assert digest(packet) == sensor_hash, (spec.episode_id, i, "input")
        action = policy.act(packet)
        assert action.dtype == np.float32
        assert action.tolist() == commands, (spec.episode_id, i, "action")
        reply = suite.step(action)
        assert (reply.done or i + 1 == 220) == (i + 1 == episode.steps)
        obs = reply.obs
    assert bool(reply.success) == episode.success

    # Outside the score. No extra control step can affect the result above.
    tail = []
    if follow and episode.success:
        for j in range(60):
            packet = select(obs)
            save_frame(folder, packet, episode.steps + j)
            reply = suite.step(policy.act(packet))
            obs = reply.obs
            tail.append(release_state(reply))
    save_frame(folder, select(obs), episode.steps + len(tail))
    return {
        "episode_id": spec.episode_id,
        "trace_sha256": sha256(data).hexdigest(),
        "steps": episode.steps,
        "success": episode.success,
        "retained": held(tail) if follow else None,
        "continuation": tail,
    }


def main():
    if not __debug__:
        raise RuntimeError("Verification requires Python assertions")
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--follow", action="store_true", help="Add 60 post-success steps")
    p.add_argument("--film", type=int, nargs="+", default=[], help="Save RGB pairs by index 0..99")
    args = p.parse_args()
    assert set(args.film) <= set(range(100))
    args.out.mkdir(parents=True)
    trace = args.result.with_suffix(".episodes")
    assert len(list(trace.glob("episode-*.json"))) == 100
    suite = LiberoSpatialSuite(episodes_per_task=10, max_steps=220)
    result = check_result(args.result, suite)
    policy = load_policy(result.policy_id)()
    policy.load()
    checks = []
    try:
        for i, (spec, episode) in enumerate(
            zip(suite.iter_episodes(seed=0, n=100), result.episodes, strict=True)
        ):
            assert (
                spec.seed == i and spec.episode_id == f"libero-spatial-t{i // 10:02d}-e{i % 10:03d}"
            )
            folder = None
            if i in args.film:
                folder = args.out / spec.episode_id
                folder.mkdir()
            obs = run(
                suite, policy, spec, episode, trace / f"episode-{i:03d}.json", args.follow, folder
            )
            record(args.out / f"episode-{i:03d}.json", obs)
            print(i, spec.episode_id, obs["steps"], obs["success"], obs["retained"], flush=True)
            checks.append(obs)
    finally:
        suite.close()
    summary = {
        "result_sha256": sha256(args.result.read_bytes()).hexdigest(),
        "roboeval_hash": content_hash(result),
        "policy_revision": result.policy_revision,
        "matched_episodes": len(checks),
        "matched_actions": sum(o["steps"] for o in checks),
        "success": sum(o["success"] for o in checks),
        "follow_steps": sum(len(o["continuation"]) for o in checks),
        "retained": sum(o["retained"] for o in checks) if args.follow else None,
        "failed": [o["episode_id"] for o in checks if not o["success"]],
        "lost_after_success": [
            o["episode_id"] for o in checks if o["success"] and o["retained"] is False
        ],
    }
    record(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
