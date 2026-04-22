"""Build a reproducibility Manifest from the current process.

Kept tiny on purpose — the only correct manifest is the one the runner
captures itself. Adapters do not get to fabricate this.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys

from roboeval.schema import Manifest


def _safe_run(cmd: list[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=5)
        return out.strip() or None
    except (subprocess.SubprocessError, OSError):
        return None


def _pip_freeze() -> list[str]:
    try:
        out = subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=30,
        )
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (subprocess.SubprocessError, OSError):
        return []


def _gpu_info() -> tuple[str | None, str | None, str | None]:
    """Return (gpu_model, driver, cuda_version) by querying nvidia-smi."""
    raw = _safe_run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    )
    if not raw:
        return None, None, None
    first = raw.splitlines()[0]
    parts = [p.strip() for p in first.split(",")]
    name = parts[0] if parts else None
    driver = parts[1] if len(parts) > 1 else None
    cuda = _safe_run(["nvcc", "--version"])
    cuda_ver = None
    if cuda:
        for token in cuda.split():
            if token.startswith("V") and "." in token:
                cuda_ver = token.lstrip("V").rstrip(",")
                break
    return name, driver, cuda_ver


def build_manifest(seed: int, command: str, container_digest: str | None = None) -> Manifest:
    gpu_model, driver, cuda = _gpu_info()
    return Manifest(
        container_digest=container_digest,
        pip_freeze=_pip_freeze(),
        python_version=platform.python_version(),
        platform=platform.platform(),
        gpu_model=gpu_model,
        gpu_driver=driver,
        cuda_version=cuda,
        seed=seed,
        command=command,
        git_commit=_safe_run(["git", "rev-parse", "HEAD"]),
    )
