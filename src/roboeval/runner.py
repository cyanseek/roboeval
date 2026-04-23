"""Core eval loop. Drives a Policy through a Suite and emits an EvalResult.

Owns the things adapters must not own:
    - Per-step timing.
    - Action jerk / saturation tracking (so all adapters report the same way).
    - Manifest construction.
    - Metric aggregation.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone

import numpy as np

from roboeval.manifest import build_manifest
from roboeval.metrics.base import Metric
from roboeval.policies.base import Policy
from roboeval.schema import EpisodeResult, EvalResult, MetricValue
from roboeval.suites.base import Suite

# Action range assumed by saturation metric. Suites with different ranges can
# override per-episode by writing 'action_sat_frac' into info themselves.
_DEFAULT_ACTION_LOW = -1.0
_DEFAULT_ACTION_HIGH = 1.0
_SAT_TOL = 1e-3


def _saturation_frac(action: np.ndarray, low: float, high: float) -> float:
    near_low = np.abs(action - low) < _SAT_TOL
    near_high = np.abs(action - high) < _SAT_TOL
    return float(np.mean(near_low | near_high))


def run_eval(
    *,
    policy: Policy,
    suite: Suite,
    metrics: Sequence[Metric],
    seed: int,
    command: str,
    n_episodes: int | None = None,
    container_digest: str | None = None,
    action_low: float = _DEFAULT_ACTION_LOW,
    action_high: float = _DEFAULT_ACTION_HIGH,
) -> EvalResult:
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()

    policy.load()

    episodes: list[EpisodeResult] = []
    _total_str = str(n_episodes) if n_episodes else "?"
    for _idx, spec in enumerate(suite.iter_episodes(seed=seed, n=n_episodes), start=1):
        print(
            f"[roboeval] episode {_idx}/{_total_str} task={spec.task} seed={spec.seed}",
            flush=True,
        )
        obs = suite.reset(spec)
        policy.reset(spec.seed)

        prev_action: np.ndarray | None = None
        jerk_sum = 0.0
        sat_accum = 0.0
        steps = 0
        success = False
        ep_t0 = time.perf_counter()

        while True:
            action = np.asarray(policy.act(obs), dtype=np.float32)
            if prev_action is not None:
                jerk_sum += float(np.linalg.norm(action - prev_action))
            sat_accum += _saturation_frac(action, action_low, action_high)
            prev_action = action

            result = suite.step(action)
            steps += 1
            obs = result.obs
            if result.done:
                success = result.success
                break
            if steps >= suite.max_steps:
                success = result.success
                break

        episodes.append(
            EpisodeResult(
                episode_id=spec.episode_id,
                task=spec.task,
                seed=spec.seed,
                success=success,
                steps=steps,
                duration_s=time.perf_counter() - ep_t0,
                metrics={
                    "jerk_l2": jerk_sum,
                    "action_sat_frac": sat_accum / steps if steps else 0.0,
                },
            )
        )
        _n_done = len(episodes)
        _n_succ = sum(1 for e in episodes if e.success)
        _elapsed = time.perf_counter() - t0
        _eta = (
            (_elapsed / _n_done) * (n_episodes - _n_done)
            if n_episodes and _n_done < n_episodes
            else 0.0
        )
        print(
            f"[roboeval]   -> {'SUCCESS' if success else 'fail   '} steps={steps} "
            f"dur={episodes[-1].duration_s:.1f}s | running {_n_succ}/{_n_done} "
            f"| elapsed {_elapsed/60:.1f}m eta {_eta/60:.1f}m",
            flush=True,
        )

    suite.close()

    aggregated: list[MetricValue] = [m.aggregate(episodes) for m in metrics]

    finished = datetime.now(timezone.utc)
    return EvalResult(
        policy_id=policy.name,
        policy_revision=policy.revision,
        suite_id=suite.name,
        suite_revision=suite.revision,
        started_at=started,
        finished_at=finished,
        wallclock_s=time.perf_counter() - t0,
        episodes=episodes,
        metrics=aggregated,
        manifest=build_manifest(seed=seed, command=command, container_digest=container_digest),
    )
