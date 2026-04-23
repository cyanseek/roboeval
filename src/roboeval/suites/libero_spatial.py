"""LIBERO-Spatial suite adapter.

Wraps the upstream LIBERO benchmark (10 tabletop spatial-reasoning tasks)
as a roboeval `Suite`. Calls upstream LIBERO unchanged — if LIBERO updates,
re-pin `revision` and re-run.

Heavy deps (mujoco, robosuite, libero) are imported lazily inside the suite
so `roboeval list suites` doesn't crash on machines without LIBERO installed.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any

import numpy as np

from roboeval.suites.base import Action, EpisodeSpec, Observation, StepResult, Suite

# Pin against whatever LIBERO commit was actually installed at run time.
# Override via constructor kwarg once we have a tagged release to point at.
# NOTE: do NOT prefix the suite name; the CLI joins as "{name}@{revision}".
LIBERO_REVISION = "upstream-main-2024"


class LiberoSpatialSuite(Suite):
    """LIBERO-Spatial: 10 tabletop manipulation tasks, 7-DoF action."""

    name = "libero-spatial"
    revision = LIBERO_REVISION
    action_dim = 7

    def __init__(
        self,
        max_steps: int = 300,
        camera_height: int = 128,
        camera_width: int = 128,
        episodes_per_task: int = 5,
        revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.max_steps = max_steps
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.episodes_per_task = episodes_per_task
        if revision is not None:
            self.revision = revision
        self._env = None
        self._current_bddl: str | None = None
        # Map episode_id -> (bddl_file, task_index, language). Populated by
        # iter_episodes, consumed by reset.
        self._spec_index: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _import_libero():
        os.environ.setdefault("MUJOCO_GL", "egl")
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        return benchmark, get_libero_path, OffScreenRenderEnv

    def iter_episodes(self, seed: int, n: int | None = None) -> Iterator[EpisodeSpec]:
        benchmark, get_libero_path, _ = self._import_libero()
        bm = benchmark.get_benchmark_dict()["libero_spatial"]()
        n_tasks = bm.n_tasks
        bddl_root = get_libero_path("bddl_files")

        # Determine episodes per task. If caller passed `n`, distribute round-
        # robin across tasks so an early stop still touches every task.
        if n is None:
            per_task = self.episodes_per_task
            total = per_task * n_tasks
        else:
            total = n
            per_task = max(1, (n + n_tasks - 1) // n_tasks)

        emitted = 0
        for ti in range(n_tasks):
            task = bm.get_task(ti)
            bddl = os.path.join(bddl_root, task.problem_folder, task.bddl_file)
            for ei in range(per_task):
                if emitted >= total:
                    return
                episode_id = f"libero-spatial-t{ti:02d}-e{ei:03d}"
                self._spec_index[episode_id] = {
                    "bddl_file": bddl,
                    "task_index": ti,
                    "language": task.language,
                }
                yield EpisodeSpec(
                    episode_id=episode_id,
                    task=task.name,
                    seed=seed + emitted,
                )
                emitted += 1

    def reset(self, spec: EpisodeSpec) -> Observation:
        _, _, OffScreenRenderEnv = self._import_libero()
        meta = self._spec_index.get(spec.episode_id)
        if meta is None:
            raise RuntimeError(
                f"Unknown episode_id {spec.episode_id!r}; "
                "iter_episodes must be called before reset."
            )
        bddl = meta["bddl_file"]
        if self._env is None or self._current_bddl != bddl:
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass
            self._env = OffScreenRenderEnv(
                bddl_file_name=bddl,
                camera_heights=self.camera_height,
                camera_widths=self.camera_width,
            )
            self._current_bddl = bddl
        self._env.seed(int(spec.seed))
        return self._env.reset()

    def step(self, action: Action) -> StepResult:
        a = np.asarray(action, dtype=np.float32).reshape(self.action_dim)
        obs, reward, done, info = self._env.step(a)
        # LIBERO sets info["success"] when the task goal is achieved. Fall
        # back to a positive terminal reward for safety.
        info_dict = info if isinstance(info, dict) else {}
        success = bool(info_dict.get("success", False)) or (
            bool(done) and float(reward) > 0.0
        )
        return StepResult(
            obs=obs,
            reward=float(reward),
            done=bool(done),
            success=success,
            info=info_dict,
        )

    def close(self) -> None:
        if self._env is not None:
            try:
                self._env.close()
            except Exception:
                pass
            self._env = None
