"""Audit only the supplementary 500-case evidence with the standard library."""

from __future__ import annotations

import ast
import json
import math
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

HEX = re.compile("[0-9a-f]{64}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def row(case, name, key, data):
    assert set(data) == {
        "episode_id",
        "trace_sha256",
        "steps",
        "success",
        "retained",
        "continuation",
    }, name
    assert key == case["case"] == data["episode_id"]
    assert case["trace"] == data["trace_sha256"]
    assert all(HEX.fullmatch(case[k]) for k in ("state", "obs", "trace"))
    assert type(data["success"]) is bool and case["success"] is data["success"]
    assert type(data["steps"]) is int and 0 < case["steps"] == data["steps"] <= 220
    series = data["continuation"]
    assert len(series) == (60 if case["success"] else 0)
    for state in series:
        assert set(state) == {"success", "width_m", "height_m"}
        assert type(state["width_m"]) is float and type(state["height_m"]) is float
        assert math.isfinite(state["width_m"]) and math.isfinite(state["height_m"])
        assert type(state["success"]) is bool
    held = bool(series) and all(
        t["success"] and t["width_m"] > 0.065 and t["height_m"] > 1.005 for t in series[-20:]
    )
    assert held is data["retained"]
    return Counter(
        episodes=1,
        steps=data["steps"],
        extra_steps=len(series),
        success=int(data["success"]),
        stable=int(held),
    )


def program(data):
    # Standalone and in-package linting can sort top-level imports differently.
    # All declarations and executable statements must otherwise match.
    imports = []
    body = []
    for node in ast.parse(data).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.dump(node))
        else:
            body.append(ast.dump(node))
    return sorted(imports), body


def wrappers(archive, root, proof):
    for name, field in [("extended.py", "source"), ("check_release.py", "script")]:
        raw = archive.read("recorded/" + name)
        assert sha256(raw).hexdigest() == proof[field]
        assert program(raw) == program((root / name).read_bytes())
    prefix = {k: proof["files"][k] for k in sorted(proof["files"])[:418]}
    seal = sha256(json.dumps(prefix, sort_keys=True).encode()).hexdigest()
    assert seal == "bce1dcdd4695c371bc5aeb3a0046e6b988d126d61c97ba4f1ccb434d655827b4"
    wrapper = sha256(archive.read("recorded/resume500.py")).hexdigest()
    assert wrapper == "e1c27d3f91c4c64b7bd74af429acc8a30aae081a13e63935a0937f87c3699423"
    assert json.loads(archive.read("recorded/resume-receipt.json")) == {
        "prefix_count": 418,
        "prefix_sha256": seal,
        "resumed_count": 82,
        "wrapper_sha256": wrapper,
        "replay_script_sha256": proof["script"],
        "summary_sha256": digest(root / "summary.json"),
    }


def check(root):
    plan = read(root / "roboeval-extra.json")
    assert digest(root / "roboeval-extra.json") == (
        "a9fae38692e123ca4fb0f806cd367654a42c445d56c57968ee39319d004aae39"
    )
    assert plan["n"] == 500 and plan["seed"] == 0 and plan["steps"] == 220
    by_index = {}
    for group, indices in plan["groups"].items():
        for index in indices:
            assert index not in by_index
            by_index[index] = group
    assert set(by_index) == set(range(50))
    info = read(root / "verification.json")
    assert digest(root / "verification.json") == (
        "af333c0bc5e2f2651b6ebb9473d80de79c7425f6efa499742e34736ab87cc3a2"
    )
    proof = read(root / "summary.json")
    assert proof["result_sha256"] == (
        "d1891c499008f5b91ca5bcc6783403f1c9e32af7a3f8937a0403783497db5e36"
    )
    assert proof["script"] == "7dfb30ea3b9582856e568aaf533a391d96797d9dd07f7abb39b91bcb4b2a9a50"
    assert proof["source"] == "3b5c56aea59425da4c6cbe5e1df3f48cbd9036fde40c1bf886b7becafc7e446d"
    assert proof["verification"] == digest(root / "verification.json")
    assert proof["release"] == plan["frozen_revision"]
    assert info["result"] == proof["content_hash"]
    assert len(info["cases"]) == len(proof["files"]) == 500
    stats = {}
    dropped = []
    failed = []
    with ZipFile(root / "records.zip") as archive:
        names = [f"episode-{i:03d}.json" for i in range(500)]
        assert archive.namelist() == names + [
            "recorded/extended.py",
            "recorded/check_release.py",
            "recorded/resume500.py",
            "recorded/resume-receipt.json",
        ]
        assert set(names) == set(proof["files"])
        wrappers(archive, root, proof)
        for i, case in enumerate(info["cases"]):
            task, index = divmod(i, 50)
            key = f"libero-spatial-t{task:02d}-e{index:03d}"
            name = names[i]
            assert archive.getinfo(name).file_size <= 20000
            raw = archive.read(name)
            assert sha256(raw).hexdigest() == proof["files"][name]
            data = json.loads(raw)
            counts = row(case, name, key, data)
            if not data["retained"]:
                dropped.append(key)
            if not data["success"]:
                failed.append(key)
            for k in ("all", by_index[index], f"task-{task}"):
                stats.setdefault(k, Counter()).update(counts)
    assert dropped == proof["not_retained"] and failed == info["failed"]
    assert stats == proof["groups"]
    for t in range(10):
        items = info["cases"][50 * t : 50 * t + 50]
        assert len({c["state"] for c in items}) == 50
    assert info["distinct_extra"] == 300
    for k in ("all", "comparison", "development", "remaining"):
        numbers = stats[k]
        group = info["totals"][k]
        assert numbers["episodes"] == group["n"]
        assert numbers["steps"] == group["steps"] and numbers["success"] == group["success"]
        print(k, dict(numbers))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This audit requires assertions")
    check(Path(__file__).resolve().parent)
