"""Canonical roboeval VLA run: SmolVLA on LIBERO-Spatial.

Mirrors ``run_random_libero_spatial.py``. Same suite, same seed schema,
same output schema — only the policy changes. The whole point of the
harness is that this script is ~10 lines of new logic.

Default checkpoint: ``HuggingFaceVLA/smolvla_libero`` (the official
LIBERO-finetuned SmolVLA, ~72% reported on libero_spatial).

Example::

    python scripts/run_smolvla_libero_spatial.py \
        --out results/smolvla_libero_spatial.json \
        --episodes-per-task 10 \
        --max-steps 220 --seed 0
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
from roboeval.policies.smolvla import DEFAULT_MODEL_ID, SmolVLAPolicy
from roboeval.runner import run_eval
from roboeval.suites.libero_spatial import LiberoSpatialSuite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=220)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional HF revision (commit sha) to pin.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--n-action-steps",
        type=int,
        default=None,
        help=(
            "Open-loop action horizon. None = checkpoint default (1 for "
            "smolvla_libero, matching the SmolVLA paper's eval setting). "
            "Set to 50 (= chunk_size) for ~50x faster wallclock at a small "
            "accuracy cost."
        ),
    )
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    suite = LiberoSpatialSuite(
        max_steps=args.max_steps,
        episodes_per_task=args.episodes_per_task,
    )
    policy = SmolVLAPolicy(
        model_id=args.model_id,
        device=args.device,
        revision=args.revision,
        n_action_steps=args.n_action_steps,
    )
    metrics = [SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()]

    n_total = args.episodes_per_task * 10  # libero-spatial has 10 tasks
    print(
        f"sweep: {n_total} episodes, max_steps={args.max_steps}, seed={args.seed}, "
        f"model={args.model_id}"
    )

    t0 = time.time()
    result = run_eval(
        policy=policy,
        suite=suite,
        metrics=metrics,
        seed=args.seed,
        command=(
            f"python scripts/run_smolvla_libero_spatial.py --out {args.out} "
            f"--episodes-per-task {args.episodes_per_task} "
            f"--max-steps {args.max_steps} --seed {args.seed} "
            f"--model-id {args.model_id}"
            + (f" --revision {args.revision}" if args.revision else "")
        ),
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
