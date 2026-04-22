"""Hashing + schema export + policy@revision CLI parsing."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from roboeval.cli import _split_revision, app
from roboeval.hashing import content_hash
from roboeval.metrics.standard import SuccessRate
from roboeval.policies.random_policy import RandomPolicy
from roboeval.runner import run_eval
from roboeval.schema import EvalResult
from roboeval.suites.dummy import DummySuite


def _fresh_result() -> EvalResult:
    return run_eval(
        policy=RandomPolicy(action_dim=DummySuite.action_dim),
        suite=DummySuite(max_steps=5),
        metrics=[SuccessRate()],
        seed=123,
        command="pytest",
        n_episodes=2,
    )


def test_content_hash_is_stable_across_wallclock() -> None:
    a = _fresh_result()
    b = _fresh_result()
    # Same seed/policy/suite → identical episodes → identical content hash,
    # even though started_at/wallclock differ.
    assert a.started_at != b.started_at or a.wallclock_s != b.wallclock_s
    assert content_hash(a) == content_hash(b)


def test_content_hash_changes_with_seed() -> None:
    a = _fresh_result()
    b = run_eval(
        policy=RandomPolicy(action_dim=DummySuite.action_dim),
        suite=DummySuite(max_steps=5),
        metrics=[SuccessRate()],
        seed=999,
        command="pytest",
        n_episodes=2,
    )
    assert content_hash(a) != content_hash(b)


def test_split_revision() -> None:
    assert _split_revision("openvla-7b") == ("openvla-7b", None)
    assert _split_revision("openvla-7b@abc123") == ("openvla-7b", "abc123")
    assert _split_revision("name@") == ("name", None)


def test_cli_run_with_revision_override(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "rev.json"
    res = runner.invoke(
        app,
        [
            "run",
            "--policy", "random@pinned-1.2.3",
            "--suite", "dummy@v0",
            "--episodes", "1",
            "--out", str(out),
        ],
    )
    assert res.exit_code == 0, res.stdout
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["policy_revision"] == "pinned-1.2.3"
    assert payload["suite_revision"] == "v0"


def test_cli_schema_export(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "schema.json"
    res = runner.invoke(app, ["schema", "export", "--out", str(out)])
    assert res.exit_code == 0, res.stdout
    schema = json.loads(out.read_text(encoding="utf-8"))
    # Must look like a JSON Schema for EvalResult.
    assert schema.get("title") == "EvalResult"
    assert "manifest" in schema.get("properties", {})


def test_cli_hash_subcommand(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "h.json"
    r = _fresh_result()
    out.write_text(r.model_dump_json(), encoding="utf-8")
    res = runner.invoke(app, ["hash", str(out)])
    assert res.exit_code == 0
    assert res.stdout.strip().startswith("sha256:")
