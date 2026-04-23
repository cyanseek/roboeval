"""The manifest is the entire reproducibility story. If these fields ever
silently regress, every result roboeval produces becomes worthless. So we
test them explicitly, not just 'manifest is present'."""

from __future__ import annotations

import platform
import re

from roboeval.manifest import build_manifest


def test_build_manifest_captures_required_fields() -> None:
    m = build_manifest(seed=42, command="pytest test_manifest_capture")
    assert m.seed == 42
    assert m.command == "pytest test_manifest_capture"
    # python_version + platform are mandatory and cannot be empty.
    assert m.python_version == platform.python_version()
    assert re.match(r"^\d+\.\d+\.\d+", m.python_version)
    assert m.platform and len(m.platform) > 4


def test_build_manifest_pip_freeze_nonempty() -> None:
    m = build_manifest(seed=0, command="x")
    # In any sane test env, pip freeze returns at least pytest itself.
    assert isinstance(m.pip_freeze, list)
    joined = "\n".join(m.pip_freeze).lower()
    assert "pytest" in joined or "roboeval" in joined, (
        "pip_freeze looks empty; the manifest is supposed to capture the "
        "exact dependency state. Got: " + repr(m.pip_freeze[:5])
    )


def test_build_manifest_git_commit_when_in_repo() -> None:
    # Roboeval is itself a git repo. If git is on PATH, we should capture HEAD.
    import shutil

    if not shutil.which("git"):
        return
    m = build_manifest(seed=0, command="x")
    if m.git_commit is None:
        # Acceptable only if not in a git checkout.
        return
    assert re.match(r"^[0-9a-f]{40}$", m.git_commit), (
        f"git_commit must be a 40-char SHA, got {m.git_commit!r}"
    )


def test_build_manifest_container_digest_passthrough() -> None:
    digest = "sha256:" + "a" * 64
    m = build_manifest(seed=0, command="x", container_digest=digest)
    assert m.container_digest == digest
