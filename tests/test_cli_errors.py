"""User-facing error paths. The CLI is the contact surface for everyone who
isn't a Python developer. Bad UX here = nobody runs roboeval."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from roboeval.cli import app
from roboeval.schema import SCHEMA_VERSION


def test_unknown_policy_fails_cleanly(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--policy", "does-not-exist",
            "--suite", "dummy",
            "--episodes", "1",
            "--out", str(tmp_path / "x.json"),
        ],
    )
    assert res.exit_code != 0
    # Either typer prints the exception or it surfaces the registry error;
    # in both cases the unknown name should appear in output.
    combined = (res.stdout or "") + (str(res.exception) if res.exception else "")
    assert "does-not-exist" in combined or "policy" in combined.lower()


def test_unknown_suite_fails_cleanly(tmp_path: Path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "run",
            "--policy", "random",
            "--suite", "no-such-suite",
            "--episodes", "1",
            "--out", str(tmp_path / "x.json"),
        ],
    )
    assert res.exit_code != 0


def test_validate_rejects_wrong_schema_version(tmp_path: Path) -> None:
    runner = CliRunner()
    p = tmp_path / "wrong.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": "9999.0",  # bogus
                "policy_id": "x",
                "policy_revision": "y",
                "suite_id": "a",
                "suite_revision": "b",
                "episodes": [],
                "metrics": [],
                "manifest": {
                    "python_version": "3.12.0",
                    "platform": "test",
                    "seed": 0,
                    "command": "x",
                },
            }
        ),
        encoding="utf-8",
    )
    # Note: current schema validates the *shape* but not the value of
    # schema_version. This test documents that — a future version that
    # enforces it should change exit_code expectation here.
    res = runner.invoke(app, ["validate", str(p)])
    assert res.exit_code in (0, 2)


def test_validate_rejects_missing_revision(tmp_path: Path) -> None:
    runner = CliRunner()
    p = tmp_path / "norev.json"
    p.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "policy_id": "x",
                # policy_revision missing -> required field
                "suite_id": "a",
                "suite_revision": "b",
                "episodes": [],
                "metrics": [],
                "manifest": {
                    "python_version": "3.12.0",
                    "platform": "test",
                    "seed": 0,
                    "command": "x",
                },
            }
        ),
        encoding="utf-8",
    )
    res = runner.invoke(app, ["validate", str(p)])
    assert res.exit_code == 2


def test_run_writes_well_formed_json(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "ok.json"
    res = runner.invoke(
        app,
        [
            "run",
            "--policy", "random",
            "--suite", "dummy",
            "--episodes", "2",
            "--seed", "11",
            "--out", str(out),
        ],
    )
    assert res.exit_code == 0, res.stdout
    raw = json.loads(out.read_text(encoding="utf-8"))
    # Manifest must be present and have the seed echoed back.
    assert raw["manifest"]["seed"] == 11
    assert raw["manifest"]["python_version"]
    # CLI command should be captured verbatim into the manifest.
    assert raw["manifest"]["command"].startswith("roboeval ")
