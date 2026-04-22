"""Stable content hash for an EvalResult, excluding non-deterministic fields.

Two runs that produce identical episodes + metrics + manifest (modulo wallclock
and timestamps) will hash to the same value. Used by the leaderboard PR queue
to detect duplicate submissions.
"""

from __future__ import annotations

import hashlib
import json

from roboeval.schema import EvalResult

_VOLATILE_TOP = {"started_at", "finished_at", "wallclock_s"}
_VOLATILE_EPISODE = {"duration_s"}


def content_hash(result: EvalResult) -> str:
    payload = json.loads(result.model_dump_json())
    for k in _VOLATILE_TOP:
        payload.pop(k, None)
    for ep in payload.get("episodes", []):
        for k in _VOLATILE_EPISODE:
            ep.pop(k, None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()
