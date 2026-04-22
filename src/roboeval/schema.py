"""Versioned, schema-validated result types for roboeval.

This module is the single most important file in the project. The whole point
of roboeval is that *every* run, from any policy on any suite, produces a
JSON document with this exact shape. If you find yourself wanting to bend the
schema for a specific adapter, the right answer is almost always to add a
metric or a tag, not a field.

Schema versioning rule:
    SCHEMA_VERSION = "MAJOR.MINOR"
    - Bump MINOR for backwards-compatible field additions.
    - Bump MAJOR for any rename, removal, or type change.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1"


class Manifest(BaseModel):
    """Reproducibility manifest. A result without one is rejected by the CLI."""

    model_config = ConfigDict(extra="forbid")

    container_digest: str | None = Field(
        default=None,
        description="OCI digest (sha256:...) of the docker image used. None if run bare.",
    )
    pip_freeze: list[str] = Field(
        default_factory=list,
        description="Output of `pip freeze` at run time.",
    )
    python_version: str = Field(..., description="e.g. '3.11.9'")
    platform: str = Field(..., description="platform.platform() string")
    gpu_model: str | None = Field(default=None, description="e.g. 'NVIDIA GeForce RTX 5090'")
    gpu_driver: str | None = Field(default=None)
    cuda_version: str | None = Field(default=None)
    seed: int = Field(..., description="Top-level seed used to derive per-episode seeds.")
    command: str = Field(..., description="Full CLI command line as invoked.")
    git_commit: str | None = Field(
        default=None, description="HEAD of the policy/suite repo if known."
    )


class MetricValue(BaseModel):
    """A single aggregated metric for an EvalResult."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    unit: str | None = None
    higher_is_better: bool = True


class EpisodeResult(BaseModel):
    """Per-episode record. Suites yield one of these per rollout."""

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    task: str
    seed: int
    success: bool
    steps: int
    duration_s: float
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Free-form per-episode scalars (jerk, energy, contact_count, ...).",
    )
    notes: str | None = None


class EvalResult(BaseModel):
    """The single artefact roboeval produces. Submit this to the leaderboard."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    policy_id: str = Field(..., description="Stable identifier, e.g. 'openvla-7b'.")
    policy_revision: str = Field(
        ...,
        description="Pinned revision (HF revision hash, git sha, package version). Required.",
    )
    suite_id: str = Field(..., description="Stable identifier, e.g. 'libero-spatial'.")
    suite_revision: str = Field(..., description="Pinned suite revision/version.")
    started_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    wallclock_s: float | None = None
    episodes: list[EpisodeResult] = Field(default_factory=list)
    metrics: list[MetricValue] = Field(
        default_factory=list,
        description="Aggregated metrics across all episodes.",
    )
    manifest: Manifest
    tags: dict[str, str] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(
        default_factory=dict,
        description="Adapter-specific extras. Never used for ranking.",
    )
