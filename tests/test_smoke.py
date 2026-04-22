"""End-to-end smoke test: random policy on the dummy suite must produce a
schema-valid EvalResult through the runner."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from roboeval.cli import app
from roboeval.metrics.standard import (
    ActionJerk,
    ActionSaturation,
    EpisodeLength,
    SuccessRate,
)
from roboeval.policies.random_policy import RandomPolicy
from roboeval.runner import run_eval
from roboeval.schema import SCHEMA_VERSION, EvalResult
from roboeval.suites.dummy import DummySuite


def test_runner_end_to_end() -> None:
    result = run_eval(
        policy=RandomPolicy(action_dim=DummySuite.action_dim),
        suite=DummySuite(max_steps=10),
        metrics=[SuccessRate(), EpisodeLength(), ActionJerk(), ActionSaturation()],
        seed=42,
        command="pytest",
        n_episodes=3,
    )

    assert result.schema_version == SCHEMA_VERSION
    assert len(result.episodes) == 3
    assert all(ep.steps > 0 for ep in result.episodes)
    assert {m.name for m in result.metrics} == {
        "success_rate",
        "episode_length",
        "action_jerk",
        "action_saturation",
    }
    assert result.manifest.seed == 42
    assert result.manifest.command == "pytest"
    # Round-trip through JSON must remain schema-valid.
    EvalResult.model_validate_json(result.model_dump_json())


def test_cli_run_and_validate(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "smoke.json"
    res = runner.invoke(
        app,
        [
            "run",
            "--policy", "random",
            "--suite", "dummy",
            "--episodes", "2",
            "--seed", "7",
            "--out", str(out),
        ],
    )
    assert res.exit_code == 0, res.stdout
    assert out.exists()

    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["policy_id"] == "random"
    assert raw["suite_id"] == "dummy"
    assert raw["manifest"]["seed"] == 7

    res2 = runner.invoke(app, ["validate", str(out)])
    assert res2.exit_code == 0


def test_validate_rejects_missing_manifest(tmp_path: Path) -> None:
    runner = CliRunner()
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "policy_id": "x",
                "policy_revision": "y",
                "suite_id": "a",
                "suite_revision": "b",
                "episodes": [],
                "metrics": [],
                # NO manifest -> must fail.
            }
        ),
        encoding="utf-8",
    )
    res = runner.invoke(app, ["validate", str(bad)])
    assert res.exit_code == 2


def test_list_includes_builtins() -> None:
    runner = CliRunner()
    pol = runner.invoke(app, ["list", "policies"])
    assert pol.exit_code == 0
    assert "random" in pol.stdout

    suites = runner.invoke(app, ["list", "suites"])
    assert suites.exit_code == 0
    assert "dummy" in suites.stdout

    metrics = runner.invoke(app, ["list", "metrics"])
    assert metrics.exit_code == 0
    for n in ("success_rate", "episode_length", "action_jerk", "action_saturation"):
        assert n in metrics.stdout
