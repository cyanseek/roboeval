"""Canonical roboeval baseline run: random policy on LIBERO-Spatial.

This is intentionally a script and not a CLI invocation: it pins the exact
(seed, episodes_per_task, max_steps) tuple that defines the baseline, so
the result is reproducible by anyone running `python scripts/run_random_libero_spatial.py`.

Expected outcome: ~0% success. Random 7-DoF actions don't solve manipulation
tasks. The point is to publish a *floor* every future policy must beat, and
to validate that roboeval's env loop, success detection, manifest capture,
and metric pipeline all work end-to-end on a real benchmark.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.policies.random_policy import RandomPolicy
from roboeval.runner import run_eval
from roboeval.suites.libero_spatial import LiberoSpatialSuite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    suite = LiberoSpatialSuite(
        max_steps=args.max_steps,
        episodes_per_task=args.episodes_per_task,
    )
    policy = RandomPolicy(action_dim=suite.action_dim)
    metrics = [SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()]

    n_total = args.episodes_per_task * 10  # libero-spatial has 10 tasks
    print(f"sweep: {n_total} episodes, max_steps={args.max_steps}, seed={args.seed}")

    t0 = time.time()
    result = run_eval(
        policy=policy,
        suite=suite,
        metrics=metrics,
        seed=args.seed,
        command=f"python scripts/run_random_libero_spatial.py --out {args.out} "
        f"--episodes-per-task {args.episodes_per_task} "
        f"--max-steps {args.max_steps} --seed {args.seed}",
        n_episodes=n_total,
    )
    print(f"done in {time.time() - t0:.1f}s")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result.model_dump_json(indent=2), encoding="utf-8")

    print(f"\nepisodes={len(result.episodes)}")
    for m in result.metrics:
        print(f"  {m.name:20s} = {m.value:.4f} {m.unit or ''}")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
